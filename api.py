"""
FastAPI Backend  —  Face Liveness Detection
Run: uvicorn api:app --reload --port 8000
"""

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pathlib import Path
from collections import deque
import base64, io, time

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "best.pt"
THRESHOLD  = 0.7
IMGSZ      = 224

# ── Load Model ────────────────────────────────────────────────────────────────
model = YOLO(MODEL_PATH)
print(f"[INFO] Model loaded : {MODEL_PATH}")
print(f"[INFO] Classes      : {model.names}")

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_face  = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(title="Liveness Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Helper: run inference on a BGR frame ─────────────────────────────────────
def run_inference(frame):
    h, w   = frame.shape[:2]
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.process(rgb)
    faces  = []

    if result.detections:
        for det in result.detections:
            bb = det.location_data.relative_bounding_box
            x1 = max(0, int(bb.xmin * w))
            y1 = max(0, int(bb.ymin * h))
            x2 = min(w, int((bb.xmin + bb.width)  * w))
            y2 = min(h, int((bb.ymin + bb.height) * h))

            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            res       = model.predict(crop, imgsz=IMGSZ, verbose=False)[0]
            probs     = res.probs.data.cpu().numpy()
            live_idx  = list(model.names.values()).index("live")
            live_prob = float(probs[live_idx])
            label     = "LIVE" if live_prob >= THRESHOLD else "SPOOF"
            color     = (0, 200, 0) if label == "LIVE" else (0, 0, 220)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            bar_y = y1 - 40 if y1 - 40 > 0 else y2
            cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + 38), color, -1)
            cv2.putText(frame, f"{label}  {live_prob*100:.1f}%",
                        (x1 + 5, bar_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (255, 255, 255), 2, cv2.LINE_AA)

            faces.append({
                "label":      label,
                "live_prob":  round(live_prob, 4),
                "spoof_prob": round(1 - live_prob, 4),
                "bbox":       [x1, y1, x2, y2],
            })

    return frame, faces


# ── Route: health check ───────────────────────────────────────────────────────
@app.get("/")
def health():
    return {"status": "ok", "model": MODEL_PATH, "classes": model.names}


# ── Route: upload image ───────────────────────────────────────────────────────
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    data  = await file.read()
    arr   = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Could not decode image"}

    annotated, faces = run_inference(frame)

    _, buf = cv2.imencode(".jpg", annotated)
    img_b64 = base64.b64encode(buf).decode("utf-8")

    return {
        "faces":        faces,
        "face_count":   len(faces),
        "annotated_image": img_b64,
    }


# ── Route: webcam stream (MJPEG) ──────────────────────────────────────────────
score_buf = deque(maxlen=10)

def webcam_generator():
    cap = cv2.VideoCapture(0)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, faces = run_inference(frame)

            if faces:
                score_buf.append(faces[0]["live_prob"])

            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" +
                   buf.tobytes() + b"\r\n")
            time.sleep(0.03)
    finally:
        cap.release()

@app.get("/stream/webcam")
def stream_webcam():
    return StreamingResponse(
        webcam_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ── Route: metrics (last N predictions) ──────────────────────────────────────
prediction_log = []

@app.post("/predict/image")
async def predict_image_logged(file: UploadFile = File(...)):
    data  = await file.read()
    arr   = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Could not decode image"}

    annotated, faces = run_inference(frame)

    for f in faces:
        prediction_log.append(f["label"])

    _, buf = cv2.imencode(".jpg", annotated)
    img_b64 = base64.b64encode(buf).decode("utf-8")

    return {
        "faces":           faces,
        "face_count":      len(faces),
        "annotated_image": img_b64,
    }

@app.get("/metrics")
def get_metrics():
    total = len(prediction_log)
    if total == 0:
        return {"total": 0, "live": 0, "spoof": 0, "live_pct": 0, "spoof_pct": 0}
    live  = prediction_log.count("LIVE")
    spoof = prediction_log.count("SPOOF")
    return {
        "total":     total,
        "live":      live,
        "spoof":     spoof,
        "live_pct":  round(live  / total * 100, 1),
        "spoof_pct": round(spoof / total * 100, 1),
    }


