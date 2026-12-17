# Numeral — Handwritten Digit Recognition

A full-stack handwritten digit recognition web application and deep learning pipeline built with **TensorFlow/Keras**, **OpenCV**, **Streamlit**, **Starlette**, and a custom HTML5/CSS/JS frontend.

**Live Streamlit App:** [https://codealphahandwrittendigitrecognition-jp9nwj3ypar54mrwy67cus.streamlit.app/](https://codealphahandwrittendigitrecognition-jp9nwj3ypar54mrwy67cus.streamlit.app/)

---

## Key Capabilities

- **Interactive Web Studio (`web/` + `src/web.py`)**:
  - **Draw Pad**: High-DPI HTML5 drawing canvas with smooth quadratic Bezier stroke interpolation, pointer/touch support, stroke thickness presets, alignment grid toggle, undo/clear controls, and optional auto-classification.
  - **Quick Sample Presets (`0–9`)**: One-click sample digits rendered directly onto the pad for instant testing.
  - **Drag-and-Drop / Clipboard Upload**: Upload `PNG`, `JPG`, `WEBP`, or `BMP` images (or paste with `Ctrl+V`) with selectable polarity (`Auto`, `Dark ink`, `Light ink`).
  - **Live Inspection & Benchmarks**: Displays the exact `28 × 28 × 1` normalized tensor sent to the CNN, `0–9` Softmax probability bars, inference latency, session history CSV export, confusion matrix, and per-class metrics.
- **MNIST-Aligned Preprocessing (`src/preprocessing.py`)**: Handles 2D grayscale, RGB, and RGBA inputs (with alpha compositing), adaptive polarity detection, connected-component noise filtering, aspect-ratio-preserving scaling, and center-of-mass alignment.
- **CLI Training & Evaluation**: Seeded training with `EarlyStopping` and `ReduceLROnPlateau` (`train_model.py`), plus automated metric exports (`evaluate_model.py`).

---

## Model Architecture & Benchmarks

```text
Input (28 × 28 × 1)
  └─▶ Conv2D (32 filters, 3×3, ReLU) ─▶ MaxPooling2D (2×2)
  └─▶ Conv2D (64 filters, 3×3, ReLU) ─▶ MaxPooling2D (2×2)
  └─▶ Flatten
  └─▶ Dense (128 units, ReLU) ─▶ Dropout (0.3)
  └─▶ Dense (10 units, Softmax)
```

Evaluated on the **MNIST Test Set (10,000 images)**:

| Metric | Value |
|---|---:|
| **Test Accuracy** | **99.13%** |
| **Test Loss** | **0.0273** |
| **Macro Avg F1-Score** | **0.9912** |
| **Weighted Avg F1-Score** | **0.9913** |

---

## Project Structure

```text
Handwritten_Digit_Recognition/
├── models/
│   └── handwritten_digit_model.keras
├── outputs/
│   └── confusion_matrix.png        # Generated confusion matrix heatmap
├── reports/
│   ├── classification_report.txt   # Text classification report
│   └── evaluation_metrics.json     # Structured JSON evaluation metrics
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, hyperparameters, logging setup
│   ├── preprocessing.py            # OpenCV preprocessing & center-of-mass alignment
│   ├── model.py                    # CNN builder, loader, inference helper
│   ├── train.py                    # Training pipeline & CLI
│   ├── evaluate.py                 # Evaluation pipeline, reporting & CLI
│   └── web.py                      # Starlette ASGI server & REST API
├── web/
│   ├── index.html                  # Studio, Benchmarks & Pipeline/API views
│   ├── styles.css                  # Custom Swiss-studio light UI stylesheet
│   └── app.js                      # Canvas drawing, upload, charts & history
├── tests/
│   ├── test_model.py               # Model architecture & inference tests
│   ├── test_preprocessing.py       # Preprocessing & edge-case tests
│   └── test_web.py                 # ASGI web & API endpoint tests
├── app.py                          # Web server entry point (Uvicorn)
├── streamlit_app.py                # Streamlit web application entry point
├── train_model.py                  # Training CLI entry point
├── evaluate_model.py               # Evaluation CLI entry point
├── preprocess_image.py             # Preprocessing compatibility facade
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Launch the Streamlit Application

```bash
streamlit run streamlit_app.py
```

### Launch the Starlette Web Application

```bash
python app.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### Train the Model

```bash
python train_model.py --epochs 5 --batch-size 64 --val-split 0.1 --seed 42
```

### Evaluate the Model

```bash
python evaluate_model.py
```

### Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

---

## REST API

- `GET /api/health` — Returns service and model availability.
- `GET /api/metrics` — Returns MNIST evaluation metrics and per-class scores.
- `POST /api/predict` — Classifies an image sent as `multipart/form-data` (`file`, optional `mode`) or `application/json` (`image_data` base64 data URL, optional `mode`).
