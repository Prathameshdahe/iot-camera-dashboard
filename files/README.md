# NEXUS — Smart Security Camera System

A full-stack AI-powered security dashboard built with Flask, OpenCV, YOLOv8, DeepFace, and a custom cyberpunk-aesthetic HTML/CSS/JS dashboard.

---

## Features

| Detection        | Technology              | Status     |
|------------------|-------------------------|------------|
| Person Detection | YOLOv8n (COCO class 0)  | ✅ Active  |
| Face Recognition | DeepFace + FaceNet      | ✅ Active  |
| Weapon Detection | YOLOv8n (custom model)  | ✅ Active  |
| Fire Detection   | YOLOv8 + HSV fallback   | ✅ Active  |
| Smoke Detection  | HSV color analysis      | ✅ Active  |
| Fall Detection   | Aspect ratio heuristic  | ✅ Active  |
| Motion Detection | MOG2 background sub.    | ✅ Active  |
| Live Recording   | OpenCV VideoWriter      | ✅ Active  |
| Auto Snapshots   | Per-alert JPEG save     | ✅ Active  |
| Face Database    | SQLite + folder system  | ✅ Active  |

---

## Antigravity Setup

### Step 1 — Create Project
1. Open Antigravity → New Project → Python
2. Set Python version to **3.10** or **3.11**
3. Upload all files from this folder

### Step 2 — Install Dependencies
In the Antigravity terminal:
```bash
pip install -r requirements.txt
```

> Note: `deepface` and `ultralytics` may take 2–3 minutes to install.

### Step 3 — Run
Set the **run command** in Antigravity to:
```bash
python app.py
```

### Step 4 — Expose Port
In Antigravity port settings, expose **port 5000**.
Open the public URL — the NEXUS dashboard loads instantly.

---

## Project Structure

```
nexus-security/
├── app.py                    ← Flask backend + SocketIO + all detection logic
├── requirements.txt
├── static/
│   └── index.html            ← Full dashboard (HTML/CSS/JS, no framework)
├── database/
│   ├── security.db           ← SQLite (auto-created)
│   └── known_faces/          ← Face images per person (auto-created)
│       ├── Rohan/
│       │   ├── photo1.jpg
│       │   └── photo2.jpg
│       └── Priya/
│           └── photo1.jpg
├── models/                   ← Drop custom YOLO weights here
├── snapshots/                ← Auto-saved alert snapshots
└── recordings/               ← MP4 recordings
```

---

## Adding Known Persons

### Via Dashboard (easiest)
1. Click **"Add Known Person"** in sidebar
2. Enter name + upload 2–5 face photos
3. Person is registered in database immediately

### Manually
Create a folder: `database/known_faces/PersonName/`
Drop 2–5 clear face photos inside.

---

## Custom YOLO Models

Download fine-tuned weights and place in `/models/`:

| Model       | Source                                     | Filename              |
|-------------|--------------------------------------------|-----------------------|
| Weapon      | Roboflow Universe → "weapon detection"     | `weapon_yolov8n.pt`   |
| Fire/Smoke  | HuggingFace → `keremberke/yolov8n-fire`    | `fire_yolov8n.pt`     |
| Mask        | HuggingFace → mask-detection              | `mask_yolov8n.pt`     |

Then in `app.py`, update:
```python
yolo_weapon = YOLO('models/weapon_yolov8n.pt')
yolo_fire   = YOLO('models/fire_yolov8n.pt')
```

---

## Dashboard Keyboard Shortcuts

| Key   | Action         |
|-------|----------------|
| Space | Toggle camera  |
| S     | Take snapshot  |
| R     | Toggle record  |
| Esc   | Close modal    |

---

## ESP32-CAM Integration (Phase 2)

When ESP32-CAM is ready, change one line in `app.py`:
```python
# Line ~125
cap = cv2.VideoCapture("http://<ESP32_IP>/stream")
```
Everything else stays identical. No other changes needed.

---

## Database Schema

**alerts** — every detection event logged automatically
**known_persons** — registered face database with appearance count
**recordings** — all video recordings with metadata

---

## Tech Stack

- **Backend**: Python 3.10, Flask 3.0, Flask-SocketIO, eventlet
- **Computer Vision**: OpenCV 4.9, Ultralytics YOLOv8, DeepFace
- **Database**: SQLite3 (zero config, embedded)
- **Frontend**: Vanilla HTML/CSS/JS (no framework), Socket.IO client
- **Fonts**: Syne, JetBrains Mono, Space Grotesk
