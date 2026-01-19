Backend Flask

Prerequisites
- Python 3.11 (venv present)
- Packages: ultralytics, opencv-python, deepface, flask, flask-cors, numpy

Env variables (optional)
- AGE_GENDER_RTSP (default: camera .22.1)
- COUNT_RTSP (default: camera .22.1)
- ENTER_EXIT_RTSP (default: camera .38.2)
- TRAJECTORY_RTSP (default: camera .38.3)
- ENTER_EXIT_MODEL (default: yolov8n.pt)

Run
```bash
venv\Scripts\Activate.ps1
pip install flask flask-cors ultralytics opencv-python deepface numpy
cd backend
python app.py
```

Open http://localhost:5000 to view the demo page.

Endpoints
- /stream/age_gender — MJPEG (YOLO + DeepFace)
- /stream/count — MJPEG (left/right counts)
- /stream/enter_exit — MJPEG (zone-based enter/exit)
- /stream/trajectory — MJPEG (trajectories + SQLite outputs/trajectories.db)


