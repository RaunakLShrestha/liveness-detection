# Face Liveness Detection

This project contains a Streamlit app and a FastAPI backend for face liveness detection using the trained model in `best.pt`.

## Project Structure

- `api.py` - FastAPI backend
- `app.py` - Streamlit UI
- `best.pt` - model weights used by both apps
- `best.onnx` - exported ONNX model
- `dataset/` - training and validation images
- `runs/` - YOLO training outputs

## Setup

1. Open a terminal in the project folder.
2. Activate the virtual environment:

```powershell
& D:\prixa\venv\Scripts\Activate.ps1
```

3. Install dependencies if needed:

```powershell
pip install -r requirements.txt
```

## Run the Streamlit App

From the `face detection` folder:

```powershell
cd "D:\prixa\face detection"
streamlit run app.py
```

Then open the app in your browser at the address shown by Streamlit.

## Run the API

From the `face detection` folder:

```powershell
cd "D:\prixa\face detection"
uvicorn api:app --reload --port 8000
```

The API health check will be available at:

```text
http://localhost:8000/
```

## Notes

- Keep `best.pt` in place, because both entry points load it directly.
- `runs/` is created by YOLO during training and does not need to be committed.