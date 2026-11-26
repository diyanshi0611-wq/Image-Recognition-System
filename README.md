# VisionLens — Image Recognition System

Real-time object & image classification web application built with **Python (TensorFlow/Keras)**, **OpenCV**, and **Flask**.

## Features

- **Real Neural Inference (TensorFlow / Keras)**: Switch live between **MobileNetV2 (Fast)**, **EfficientNetB0 (Balanced)**, and **ResNet50V2 (High Accuracy)** trained on ImageNet (1,000 object categories).
- **OpenCV Preprocessing & Visual Diagnostics**:
  - Automatic EXIF upright normalization, transparent PNG/WebP compositing onto clean white backgrounds, and center-square-crop or full-frame resizing.
  - Real-time **Laplacian sharpness scoring**, **luminance/contrast metrics**, **adaptive Canny edge density + edge contour map**, and **K-Means dominant color palette extraction**.
- **Grad-CAM Visual Attention**: Live gradient-weighted class activation mapping rendered with OpenCV `COLORMAP_TURBO` to show which regions drove the model's top prediction.
- **Flexible Input**: Drag & drop, file browser, clipboard paste (`Ctrl+V`), and live webcam capture.
- **Local History (SQLite)**: Stores real prediction results and thumbnails locally in `data/predictions.db` with search, reload, and delete controls.

## Project Structure

- `app.py` — Flask application, API routes, error handlers, and startup model warm-up
- `run.py` — Production Waitress WSGI server entry point
- `classifier.py` — TensorFlow/Keras multi-model loader, OpenCV preprocessing, diagnostics, and Grad-CAM
- `storage.py` — SQLite persistence and uploaded image management
- `templates/index.html` — Responsive web interface
- `static/css/styles.css` — Adaptive light/dark theme and accessible layout
- `static/js/app.js` — Client-side upload, paste, webcam capture, visual inspector, and history UI
- `tests/test_app.py` — Automated end-to-end integration tests

## Running the App

Using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe run.py
```

Or with Flask directly:

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
