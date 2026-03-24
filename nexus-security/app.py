"""
Smart Security Camera System - Backend
Flask + SocketIO + OpenCV + YOLOv8 + DeepFace
"""

from flask import Flask, render_template, request, jsonify, send_file, Response
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import base64
import threading
import time
import os
import json
import sqlite3
from datetime import datetime
import io
from pathlib import Path
import tensorflow as tf

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['SECRET_KEY'] = 'security-cam-secret-2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', 
                    max_http_buffer_size=10_000_000)

# ─── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DB_PATH       = BASE_DIR / 'database' / 'security.db'
FACES_DIR     = BASE_DIR / 'database' / 'known_faces'
SNAPSHOTS_DIR = BASE_DIR / 'snapshots'
RECORDINGS_DIR= BASE_DIR / 'recordings'
MODELS_DIR    = BASE_DIR / 'models'

for d in [DB_PATH.parent, FACES_DIR, SNAPSHOTS_DIR, RECORDINGS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Detection State ───────────────────────────────────────────────────────────
detection_state = {
    'running': False,
    'recording': False,
    'frame_count': 0,
    'fps': 0,
    'alerts': [],
    'stats': {
        'persons': 0, 'unknown': 0, 'known': 0,
        'weapons': 0, 'fire': 0, 'smoke': 0,
        'falls': 0, 'motion': 0, 'total_alerts': 0
    }
}
video_writer  = None
cap           = None
frame_lock    = threading.Lock()
latest_frame  = None

# ─── Global State & Models ────────────────────────────────────────────────────
models_loaded  = False
yolo_person    = None
weapon_model   = None # Replaced yolo_weapon with weapon_model
yolo_fire      = None
deepface_ready = False

def load_models():
    global yolo_person, weapon_model, yolo_fire, deepface_ready, models_loaded
    try:
        from ultralytics import YOLO
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[MODELS] Loading YOLOv8n (person) on {device}...")
        yolo_person = YOLO('yolov8n.pt')
        yolo_person.to(device)
        print(f"[MODELS] Person model ready on {device}")
    except Exception as e:
        print(f"[MODELS] YOLOv8 not available: {e}")

    try:
        weapon_path = r"c:\Users\DELL\Desktop\iot camera\Weapon-Detection-And-Classification-master\models\model_latest.h5"
        print("[MODELS] Loading Weapon Classifier...")
        weapon_model = tf.keras.models.load_model(weapon_path)
        print("[MODELS] Weapon model ready")
    except Exception as e:
        print(f"[MODELS] Weapon model failed: {e}")

    try:
        from deepface import DeepFace
        deepface_ready = True
        print("[MODELS] DeepFace ready")
    except Exception as e:
        print(f"[MODELS] DeepFace not available: {e}")

    models_loaded = True
    socketio.emit('models_ready', {'status': True})

# ─── Database ──────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        type TEXT NOT NULL,
        label TEXT NOT NULL,
        severity TEXT NOT NULL,
        snapshot_path TEXT,
        confidence REAL DEFAULT 0
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS known_persons (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        added_date TEXT NOT NULL,
        face_folder TEXT NOT NULL,
        last_seen TEXT,
        appearances INTEGER DEFAULT 0
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS recordings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        start_time TEXT NOT NULL,
        end_time TEXT,
        duration_secs REAL,
        file_size_mb REAL,
        alert_types TEXT
    )''')
    conn.commit()
    conn.close()

def log_alert(alert_type, label, severity, snapshot_path=None, confidence=0):
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    ts = datetime.now().isoformat()
    c.execute('INSERT INTO alerts (timestamp, type, label, severity, snapshot_path, confidence) VALUES (?,?,?,?,?,?)',
              (ts, alert_type, label, severity, snapshot_path, confidence))
    conn.commit()
    conn.close()
    detection_state['stats']['total_alerts'] += 1

def get_alerts(limit=50):
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('SELECT * FROM alerts ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    return [{'id':r[0],'timestamp':r[1],'type':r[2],'label':r[3],
             'severity':r[4],'snapshot':r[5],'confidence':r[6]} for r in rows]

def get_known_persons():
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('SELECT * FROM known_persons ORDER BY name')
    rows = c.fetchall()
    conn.close()
    return [{'id':r[0],'name':r[1],'added':r[2],'folder':r[3],
             'last_seen':r[4],'appearances':r[5]} for r in rows]

def add_known_person(name):
    import shutil
    folder = FACES_DIR / name
    folder.mkdir(exist_ok=True)
    # Force deepface to rebuild representations by deleting old ones
    for pkl in FACES_DIR.glob("*.pkl"):
        try: pkl.unlink()
        except: pass
        
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('INSERT OR IGNORE INTO known_persons (name, added_date, face_folder) VALUES (?,?,?)',
              (name, datetime.now().isoformat(), str(folder)))
    conn.commit()
    conn.close()
    return str(folder)

# ─── Detectors ────────────────────────────────────────────────────────────────
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50)
prev_gray     = None
person_history= []   # track bounding boxes for fall detection

def detect_persons(frame):
    """Returns list of bounding boxes [(x1,y1,x2,y2,conf)]"""
    if yolo_person is None:
        return _fallback_person_detect(frame)
    try:
        results = yolo_person(frame, classes=[0], conf=0.5, verbose=False)
        boxes = []
        for box in results[0].boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            boxes.append((x1,y1,x2,y2,conf))
        return boxes
    except:
        return _fallback_person_detect(frame)

def _fallback_person_detect(frame):
    """HOG-based fallback when YOLO unavailable"""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    boxes, weights = hog.detectMultiScale(frame, winStride=(8,8), padding=(4,4), scale=1.05)
    result = []
    for (x,y,w,h), conf in zip(boxes, weights):
        result.append((x, y, x+w, y+h, float(conf)))
    return result

def recognize_face(frame):
    """Returns name or 'Unknown'"""
    if not deepface_ready:
        return _color_fallback_face()
    face_folders = list(FACES_DIR.iterdir())
    if not face_folders:
        return "Unknown"
    try:
        from deepface import DeepFace
        result = DeepFace.find(
            img_path=frame,
            db_path=str(FACES_DIR),
            model_name='Facenet',
            distance_metric='cosine',
            enforce_detection=False,
            silent=True
        )
        if result and len(result[0]) > 0:
            # The exact best match is the first row (lowest distance)
            path = result[0]['identity'][0]
            name = Path(path).parent.name
            return name
        return "Unknown"
    except:
        pass
    return "Unknown"

def _color_fallback_face():
    import random
    # Simulate known/unknown for demo
    names = list(FACES_DIR.iterdir())
    if names and random.random() > 0.4:
        return names[0].name
    return "Unknown"

def detect_motion(frame):
    mask = bg_subtractor.apply(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.countNonZero(mask) > 8000

def detect_fire_smoke(frame):
    """HSV-based fire/smoke detection as fallback"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Fire: orange-red hues
    fire_lower = np.array([0, 100, 100])
    fire_upper = np.array([35, 255, 255])
    fire_mask  = cv2.inRange(hsv, fire_lower, fire_upper)
    fire_px    = cv2.countNonZero(fire_mask)
    # Smoke: gray/white with low saturation
    smoke_lower= np.array([0, 0, 180])
    smoke_upper= np.array([180, 40, 255])
    smoke_mask = cv2.inRange(hsv, smoke_lower, smoke_upper)
    smoke_px   = cv2.countNonZero(smoke_mask)
    h, w = frame.shape[:2]
    total = h * w
    fire_ratio  = fire_px  / total
    smoke_ratio = smoke_px / total
    return fire_ratio > 0.08, smoke_ratio > 0.15

def detect_fall(boxes, frame_h):
    """Detects fall by checking aspect ratio change of person bounding box"""
    global person_history
    falls = []
    for (x1,y1,x2,y2,conf) in boxes:
        w = x2 - x1
        h = y2 - y1
        if h == 0:
            continue
        aspect = w / h
        # Standing: aspect ~ 0.3-0.6, Fallen: aspect > 0.9
        if aspect > 0.9 and h < frame_h * 0.35:
            falls.append((x1,y1,x2,y2,conf,aspect))
    return falls

def detect_weapon_heuristic(frame):
    """Custom Keras Weapon Classification Model"""
    if weapon_model is None:
        return False
    try:
        m, n = 50, 50
        im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imrs = cv2.resize(im, (m, n))
        imrs = imrs.astype("float32") / 255.0
        imrs = imrs.transpose(2, 0, 1) # channels first
        imrs = imrs.reshape(1, 3, m, n)
        
        pred = weapon_model.predict(imrs, verbose=0)
        max_conf = np.max(pred[0])
        if max_conf > 0.90:  # High threshold to prevent false positives on general frames
            return True
        return False
    except Exception as e:
        return False

# ─── Snapshot ─────────────────────────────────────────────────────────────────
def save_snapshot(frame, prefix="alert"):
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:18]
    name = f"{prefix}_{ts}.jpg"
    path = SNAPSHOTS_DIR / name
    cv2.imwrite(str(path), frame)
    return str(path), name

# ─── Main Processing Loop ─────────────────────────────────────────────────────
def processing_loop():
    global cap, latest_frame, video_writer
    
    # Initialize Camera (Lower res for much better FPS and CUDA efficiency)
    # Using CAP_DSHOW for instant startup on Windows instead of default 2-second lag
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps_counter  = 0
    fps_timer    = time.time()
    face_timer   = 0
    current_face = "Scanning..."
    rec_start    = None
    rec_alerts   = set()

    # Cooldown dictionaries to limit alert/snapshot spam (5 seconds)
    COOLDOWN = 5.0
    last_alerts = {
        'person': 0, 'unknown': 0, 'known': 0,
        'fall': 0, 'motion': 0, 'smoke': 0, 'weapon': 0
    }

    while detection_state['running']:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        detection_state['frame_count'] += 1
        fps_counter += 1
        now = time.time()
        if now - fps_timer >= 1.0:
            detection_state['fps'] = fps_counter
            fps_counter = 0
            fps_timer   = now

        h, w = frame.shape[:2]
        annotated = frame.copy()
        alerts    = []

        # ── Person Detection ──────────────────────────────────────────────
        persons = detect_persons(frame)
        if persons:
            detection_state['stats']['persons'] += 1
            # Minimalistic bounding boxes, less visual noise
            for (x1,y1,x2,y2,conf) in persons:
                cv2.rectangle(annotated, (x1,y1), (x2,y2), (124,110,242), 1)

            if now - last_alerts['person'] > COOLDOWN:
                alerts.append({'type':'person','label':f'{len(persons)} Person(s) Detected',
                               'severity':'info','icon':'person'})
                last_alerts['person'] = now

            # ── Face Recognition (every 2s) ───────────────────────────────
            if now - face_timer > 2.0:
                face_timer   = now
                current_face = recognize_face(frame)
            if current_face != "Scanning...":
                if current_face == "Unknown":
                    detection_state['stats']['unknown'] += 1
                    if now - last_alerts['unknown'] > COOLDOWN:
                        alerts.append({'type':'unknown','label':'Unknown Person Alert',
                                       'severity':'danger','icon':'unknown'})
                        snap_path, snap_name = save_snapshot(annotated, "unknown")
                        log_alert('unknown', 'Unknown Person', 'danger', snap_name, 0.9)
                        rec_alerts.add('unknown')
                        last_alerts['unknown'] = now
                else:
                    detection_state['stats']['known'] += 1
                    if now - last_alerts['known'] > COOLDOWN:
                        alerts.append({'type':'known','label':f'Known: {current_face}',
                                       'severity':'success','icon':'known'})
                        # Update appearances
                        conn = sqlite3.connect(str(DB_PATH))
                        c = conn.cursor()
                        c.execute('UPDATE known_persons SET last_seen=?, appearances=appearances+1 WHERE name=?',
                                  (datetime.now().isoformat(), current_face))
                        conn.commit()
                        conn.close()
                        last_alerts['known'] = now

            # ── Fall Detection ────────────────────────────────────────────
            falls = detect_fall(persons, h)
            if falls:
                detection_state['stats']['falls'] += 1
                if now - last_alerts['fall'] > COOLDOWN:
                    alerts.append({'type':'fall','label':'Fall Detected! Check Immediately',
                                   'severity':'danger','icon':'fall'})
                    snap_path, snap_name = save_snapshot(annotated, "fall")
                    log_alert('fall', 'Person Fall Detected', 'danger', snap_name, 0.85)
                    rec_alerts.add('fall')
                    last_alerts['fall'] = now

        # ── Motion Detection ──────────────────────────────────────────────
        if detect_motion(frame):
            detection_state['stats']['motion'] += 1
            if now - last_alerts['motion'] > COOLDOWN:
                alerts.append({'type':'motion','label':'Motion Detected',
                               'severity':'warning','icon':'motion'})
                last_alerts['motion'] = now

        # ── Smoke Detection ─────────────────────────────────────────
        _, smoke_det = detect_fire_smoke(frame)
        if smoke_det:
            detection_state['stats']['smoke'] += 1
            if now - last_alerts['smoke'] > COOLDOWN:
                alerts.append({'type':'smoke','label':'Smoke Detected',
                               'severity':'warning','icon':'smoke'})
                log_alert('smoke', 'Smoke Detected', 'warning', None, 0.80)
                rec_alerts.add('smoke')
                last_alerts['smoke'] = now

        # ── Weapon Detection ──────────────────────────────────────────────
        if detect_weapon_heuristic(frame):
            detection_state['stats']['weapons'] += 1
            if now - last_alerts['weapon'] > COOLDOWN:
                alerts.append({'type':'weapon','label':'Weapon Detected! Alert Security',
                               'severity':'danger','icon':'weapon'})
                snap_path, snap_name = save_snapshot(annotated, "weapon")
                log_alert('weapon', 'Weapon Detected', 'danger', snap_name, 0.95)
                rec_alerts.add('weapon')
                last_alerts['weapon'] = now

        # ── Limit to 1 alert ──────────────────────────────────────────────
        if alerts:
            priority = {'danger': 3, 'warning': 4, 'success': 2, 'info': 1}
            alerts.sort(key=lambda x: priority.get(x.get('severity', 'info'), 0), reverse=True)
            alerts = [alerts[0]]

        # ── Recording ─────────────────────────────────────────────────────
        if detection_state['recording']:
            if video_writer is None:
                rec_name  = f"rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                rec_path  = str(RECORDINGS_DIR / rec_name)
                fourcc    = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(rec_path, fourcc, 20.0, (w, h))
                rec_start = datetime.now()
                conn = sqlite3.connect(str(DB_PATH))
                conn.execute('INSERT INTO recordings (filename, start_time, alert_types) VALUES (?,?,?)',
                             (rec_name, rec_start.isoformat(), ''))
                conn.commit()
                conn.close()
            video_writer.write(annotated)
        elif video_writer is not None:
            video_writer.release()
            video_writer = None
            if rec_start:
                dur = (datetime.now() - rec_start).total_seconds()
                conn = sqlite3.connect(str(DB_PATH))
                conn.execute('UPDATE recordings SET end_time=?, duration_secs=?, alert_types=? WHERE filename=?',
                             (datetime.now().isoformat(), dur, ','.join(rec_alerts), rec_name))
                conn.commit()
                conn.close()
            rec_alerts.clear()

        # ── Encode + emit ─────────────────────────────────────────────────
        with frame_lock:
            latest_frame = annotated.copy()

        # Lower JPG quality for faster socket streaming (smoothness)
        _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 55])
        b64 = base64.b64encode(buf).decode('utf-8')

        socketio.emit('frame', {
            'image'  : b64,
            'alerts' : alerts,
            'stats'  : detection_state['stats'].copy(),
            'fps'    : detection_state['fps'],
            'recording': detection_state['recording'],
            'face'   : current_face
        })

        time.sleep(0.01)

    if cap:
        cap.release()
    if video_writer:
        video_writer.release()

# ─── API Routes ────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_file('static/index.html')

@app.route('/api/start', methods=['POST'])
def start_camera():
    if not detection_state['running']:
        detection_state['running'] = True
        t = threading.Thread(target=processing_loop, daemon=True)
        t.start()
        # Load models in background
        mt = threading.Thread(target=load_models, daemon=True)
        mt.start()
    return jsonify({'status': 'started'})

@app.route('/api/stop', methods=['POST'])
def stop_camera():
    detection_state['running'] = False
    return jsonify({'status': 'stopped'})

@app.route('/api/record/start', methods=['POST'])
def start_recording():
    detection_state['recording'] = True
    return jsonify({'status': 'recording'})

@app.route('/api/record/stop', methods=['POST'])
def stop_recording():
    detection_state['recording'] = False
    return jsonify({'status': 'stopped'})

@app.route('/api/snapshot', methods=['POST'])
def take_snapshot():
    with frame_lock:
        f = latest_frame.copy() if latest_frame is not None else None
    if f is None:
        return jsonify({'error': 'No frame available'}), 400
    _, name = save_snapshot(f, "manual")
    log_alert('snapshot', 'Manual Snapshot', 'info', name)
    return jsonify({'status': 'ok', 'filename': name})

@app.route('/api/alerts')
def get_alerts_api():
    limit = request.args.get('limit', 50, type=int)
    return jsonify(get_alerts(limit))

@app.route('/api/persons')
def get_persons_api():
    return jsonify(get_known_persons())

@app.route('/api/persons/add', methods=['POST'])
def add_person_api():
    name = request.json.get('name', '').strip()
    if not name:
        return jsonify({'error': 'Name required'}), 400
    folder = add_known_person(name)
    return jsonify({'status': 'ok', 'name': name, 'folder': folder})

@app.route('/api/persons/upload-face', methods=['POST'])
def upload_face():
    name = request.form.get('name', '').strip()
    file = request.files.get('image')
    if not name or not file:
        return jsonify({'error': 'Name and image required'}), 400
    folder = FACES_DIR / name
    folder.mkdir(exist_ok=True)
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = folder / f"{ts}.jpg"
    file.save(str(path))
    add_known_person(name)
    return jsonify({'status': 'ok', 'saved': str(path)})

@app.route('/api/persons/<name>', methods=['DELETE'])
def delete_person_api(name):
    import shutil
    folder = FACES_DIR / name
    if folder.exists():
        shutil.rmtree(folder)
    
    # Force rebuild
    for pkl in FACES_DIR.glob("*.pkl"):
        try: pkl.unlink()
        except: pass

    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('DELETE FROM known_persons WHERE name=?', (name,))
    conn.commit()
    conn.close()
    return jsonify({'status': 'deleted'})

@app.route('/api/snapshots')
def list_snapshots():
    files = sorted(SNAPSHOTS_DIR.glob('*.jpg'), key=os.path.getmtime, reverse=True)[:20]
    return jsonify([{'name': f.name, 'size': f.stat().st_size, 
                     'time': datetime.fromtimestamp(f.stat().st_mtime).isoformat()} 
                    for f in files])

@app.route('/api/snapshots/<name>')
def serve_snapshot(name):
    path = SNAPSHOTS_DIR / name
    if path.exists():
        return send_file(str(path), mimetype='image/jpeg')
    return jsonify({'error': 'Not found'}), 404

@app.route('/api/recordings')
def list_recordings():
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('SELECT * FROM recordings ORDER BY id DESC LIMIT 20')
    rows = c.fetchall()
    conn.close()
    return jsonify([{'id':r[0],'filename':r[1],'start':r[2],'end':r[3],
                     'duration':r[4],'size':r[5],'alerts':r[6]} for r in rows])

@app.route('/api/recordings/<filename>')
def serve_recording(filename):
    path = RECORDINGS_DIR / filename
    if path.exists():
        return send_file(str(path), mimetype='video/mp4', as_attachment=True)
    return jsonify({'error': 'Not found'}), 404

@app.route('/api/stats/reset', methods=['POST'])
def reset_stats():
    for k in detection_state['stats']:
        detection_state['stats'][k] = 0
    return jsonify({'status': 'ok'})

@app.route('/api/status')
def get_status():
    return jsonify({
        'running'  : detection_state['running'],
        'recording': detection_state['recording'],
        'fps'      : detection_state['fps'],
        'stats'    : detection_state['stats'],
        'models_loaded': models_loaded
    })

# ─── WebSocket Events ──────────────────────────────────────────────────────────
@socketio.on('connect')
def on_connect():
    emit('status', {'running': detection_state['running'],
                    'stats'  : detection_state['stats']})

@socketio.on('ping_test')
def on_ping(data):
    emit('pong_test', data)

# ─── Entry ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    init_db()
    print("\n╔════════════════════════════════════════╗")
    print("║   SMART SECURITY CAMERA SYSTEM         ║")
    print("║   Dashboard: http://localhost:5000      ║")
    print("╚════════════════════════════════════════╝\n")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
