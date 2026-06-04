# Face Liveness Detection

Real-time face liveness detection for classifying detected faces as `LIVE` or `SPOOF`.
The project uses MediaPipe for face detection and a YOLO classification model for
liveness prediction.

## Features

- Streamlit demo app for image upload, webcam inference, and session metrics.
- FastAPI backend for image prediction, webcam MJPEG streaming, and metrics.
- YOLO model loading from `best.pt` with optional ONNX export stored locally.
- Training and evaluation notebooks for the live/spoof dataset.

## Project Structure

```text
.
├── app.py                 # Streamlit UI
├── api.py                 # FastAPI service
├── requirements.txt       # Python dependencies
├── run.bat                # Windows helper for the Streamlit app
├── train.ipynb            # Training notebook
├── evaluate.ipynb         # Evaluation notebook
├── webcam.ipynb           # Webcam experiments
├── main.ipynb             # Project scratch notebook
└── confusion_matrix.png   # Evaluation output kept in git
```

Large local assets such as `dataset/`, `runs/`, `venv/`, `best.pt`, `best.onnx`,
and other model files are intentionally ignored by git.

## Requirements

- Python 3.10 or 3.11 recommended.
- A webcam for live detection.
- `best.pt` in the project root before running `app.py` or `api.py`.

## Setup

From the `face detection` folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you already use the existing `venv/` folder, activate it instead:

```powershell
.\venv\Scripts\Activate.ps1
```

## Run the Streamlit App

```powershell
streamlit run app.py
```

The app includes:

- Upload Image: upload a face image and view the annotated prediction.
- Live Webcam: select a camera and run live liveness detection.
- Metrics: view counts from the current Streamlit session.

## Run the FastAPI Service

```powershell
uvicorn api:app --reload --port 8000
```

Open the interactive API docs at:

```text
http://127.0.0.1:8000/docs
```

### API Endpoints

- `GET /` returns health, model path, and class names.
- `POST /predict/image` accepts form field `file` and returns detected faces,
  face count, and a base64 JPEG annotated image.
- `GET /stream/webcam` returns an MJPEG webcam stream with live/spoof overlays.
- `GET /metrics` returns simple recent prediction counts and percentages.

Example image request:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/image" `
  -F "file=@path\to\image.jpg"
```

## Training and Evaluation

- Put training data under `dataset/` with the expected live/spoof class folders.
- Use `train.ipynb` to train or fine-tune the classifier.
- Use `evaluate.ipynb` to inspect model quality and regenerate evaluation plots.
- YOLO training outputs are written to `runs/`, which is ignored by git.

## Git Ignore Notes

The `.gitignore` is configured to keep generated and heavy local files out of
the repository, including:

- Python caches and virtual environments.
- Notebook checkpoints.
- Model artifacts such as `.pt`, `.onnx`, `.pth`, `.ckpt`, and `.tflite`.
- Training outputs such as `runs/`, `results/`, `outputs/`, and `weights/`.
- Local datasets, uploads, captures, and environment files.

Run this any time you want to confirm the working tree is clean:

```powershell
git status --short
```
