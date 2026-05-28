"""
Streamlit  —  Face Liveness Detection (single file)
Run: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from collections import deque
from PIL import Image
import io, base64, time
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH    = "best.pt"
THRESHOLD     = 0.7
SMOOTH_FRAMES = 10
IMGSZ         = 224

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

@st.cache_resource
def load_detector():
    mp_face = mp.solutions.face_detection
    return mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)


@st.cache_resource
def find_available_cameras(max_index=5):
    available = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            available.append(index)
        cap.release()
    return available or [0]

model    = load_model()
detector = load_detector()

# ── Session state ─────────────────────────────────────────────────────────────
if "log" not in st.session_state:
    st.session_state.log = []          # list of "LIVE" / "SPOOF"

# ── Helper: run inference on BGR frame ───────────────────────────────────────
def run_inference(frame):
    h, w  = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
            })

    return frame, faces


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Liveness Detection", page_icon="🎭", layout="wide")
st.title("🎭 Face Liveness Detection")
st.markdown("---")

page = st.sidebar.radio("Navigate", ["📷 Upload Image", "📹 Live Webcam", "📊 Metrics"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Model: `{MODEL_PATH}`")
st.sidebar.caption(f"Threshold: `{THRESHOLD}`")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Upload Image
# ══════════════════════════════════════════════════════════════════════════════
if page == "📷 Upload Image":
    st.subheader("📷 Upload Image")
    uploaded = st.file_uploader("Choose a face image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        frame      = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original**")
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

        with st.spinner("Running inference …"):
            annotated, faces = run_inference(frame.copy())

        with col2:
            st.markdown("**Annotated**")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

        st.markdown("---")
        if not faces:
            st.warning("No faces detected.")
        else:
            st.subheader(f"🔍 {len(faces)} face(s) detected")
            for i, face in enumerate(faces):
                icon = "🟢" if face["label"] == "LIVE" else "🔴"
                with st.expander(f"{icon} Face {i+1} — {face['label']}", expanded=True):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Result",      face["label"])
                    c2.metric("Live Score",  f"{face['live_prob']*100:.1f}%")
                    c3.metric("Spoof Score", f"{face['spoof_prob']*100:.1f}%")
                    st.progress(face["live_prob"],
                                text=f"Live confidence: {face['live_prob']*100:.1f}%")
                    st.session_state.log.append(face["label"])


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Live Webcam
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📹 Live Webcam":
    st.subheader("📹 Live Webcam")

    camera_options = find_available_cameras()
    camera_index = st.selectbox(
        "Select webcam",
        camera_options,
        format_func=lambda index: f"Webcam {index}",
    )
    run       = st.toggle("Start webcam", value=False)
    frame_box = st.empty()
    info_box  = st.empty()
    score_buf = deque(maxlen=SMOOTH_FRAMES)

    if run:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            st.error("Could not open webcam.")
        else:
            while run:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated, faces = run_inference(frame)

                if faces:
                    score_buf.append(faces[0]["live_prob"])
                    avg   = np.mean(score_buf)
                    label = "🟢 LIVE" if avg >= THRESHOLD else "🔴 SPOOF"
                    info_box.metric("Decision", label, f"avg score: {avg*100:.1f}%")
                    st.session_state.log.append(faces[0]["label"])
                else:
                    info_box.info("No face detected")

                frame_box.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_column_width=True,
                )

            cap.release()
    else:
        frame_box.info("Select a webcam and toggle **Start webcam** above to begin.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Metrics
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Metrics":
    st.subheader("📊 Session Metrics")

    log   = st.session_state.log
    total = len(log)

    if total == 0:
        st.warning("No predictions yet — upload images or use the webcam first.")
    else:
        live  = log.count("LIVE")
        spoof = log.count("SPOOF")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total",      total)
        c2.metric("Live",       live)
        c3.metric("Spoof",      spoof)
        c4.metric("Live Rate",  f"{live/total*100:.1f}%")

        st.markdown("---")
        df = pd.DataFrame({"Class": ["LIVE", "SPOOF"], "Count": [live, spoof]})
        st.bar_chart(df.set_index("Class"))

    if st.button("🗑 Clear log"):
        st.session_state.log = []
        st.rerun()
