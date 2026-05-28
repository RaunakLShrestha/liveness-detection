# Face Liveness Detection

Real-time face liveness detection (live vs spoof) with a lightweight YOLO-based classifier.

Features
- Live demo UI via Streamlit (`app.py`).
- Programmatic inference and streaming via FastAPI (`api.py`).
- Model weights: `best.pt` (PyTorch) and `best.onnx` (exported).

Quick Start
1. Create and activate a Python virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the Streamlit demo (from the `face detection` folder):

```powershell
streamlit run app.py
```

4. Run the API server:

```powershell
uvicorn api:app --reload --port 8000
```

API Endpoints
- `GET /` — health check (model and class names).
- `POST /predict/image` — upload an image file (form `file`) → returns `faces`, `face_count`, and `annotated_image` (base64 JPEG).
- `GET /stream/webcam` — MJPEG webcam stream with live/spoof overlays.
- `GET /metrics` — simple counts/percentages for recent predictions.

Project Layout (key files)
- `api.py` — FastAPI inference + webcam stream.
- `app.py` — Streamlit demo UI.
- `best.pt`, `best.onnx` — trained model weights.
- `dataset/` — training & validation images (live / spoof).
- `train.ipynb`, `evaluate.ipynb`, `webcam.ipynb` — notebooks for training and evaluation.

Training
- Use `train.ipynb` to train or fine-tune the model on `dataset/`.
- YOLO outputs are stored in `runs/` (ignored by `.gitignore`).

Notes
- Keep `best.pt` available for the apps to load. Large model files are ignored by `.gitignore`.
- The API returns an annotated image as base64 for easy embedding in UIs.

If you'd like, I can add example `curl` requests for the API or a short demo notebook for inference.