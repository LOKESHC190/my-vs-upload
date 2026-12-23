# Tomato Leaf Disease Detection & Severity Analysis

A full-stack AI web application for **tomato leaf detection, diseased-region segmentation, severity estimation, and actionable remedy recommendations**. Built with a **FastAPI + PyTorch + OpenCV** backend and a **React + Vite** frontend.

---

## Key Features

- **Single & Batch Analysis:** Upload one image (`POST /detect`) or multiple JPG/PNG leaf images (`POST /detect-batch`) for analysis.
- **Leaf Detection & Cropping:** Modular `RTDETRDetector` wrapper with an HSV/contour-based OpenCV heuristic fallback for local development without detector weights.
- **Disease Region Segmentation:** Modular `Mask2FormerSegmenter` wrapper with a color-and-texture OpenCV fallback segmentation mask generator.
- **10-Class ResNet18 Classifier:** Loads a trained PyTorch checkpoint (`backend/model_weights/tomato_resnet18_best.pth`) when available, with a healthy-leaf confidence override and heuristic fallback when no checkpoint is present.
- **Quantitative Severity Scoring:** Computes exact infected-pixel percentage and classifies severity into `Healthy`, `Low`, `Medium`, or `High`.
- **Actionable Remedy Knowledge Base:** Returns structured precautions, organic remedies, chemical remedies, and fertilizer advice from `backend/data/disease_info.json`.
- **Visual Overlay Output:** Serves both the original upload and the annotated segmented result image directly from the API.
- **Notebook Included:** `Leaf Detection, Segmentation, Model .ipynb` documents the modeling workflow alongside the production codebase.

---

## Architecture

```mermaid
flowchart LR
    A["React + Vite Frontend<br/>(Upload & Result Dashboard)"] -->|POST /detect or /detect-batch| B["FastAPI Backend<br/>(backend/main.py)"]
    B --> C["Leaf Detection & Crop<br/>(RTDETRDetector)"]
    C --> D["Disease Segmentation<br/>(Mask2FormerSegmenter)"]
    D --> E["Severity Scoring<br/>(severity.py)"]
    C --> F["Disease Classification<br/>(TomatoDiseaseClassifier / ResNet18)"]
    F --> G["Remedy Lookup<br/>(data/disease_info.json)"]
    E --> H["Overlay Renderer<br/>(utils/segment.py)"]
    F --> H
    G --> A
    H -->|Original & Segmented Images| A
```

> **Note on model modes:** Out of the box, `GET /health` reports whether each stage is running in `real`/`trained` mode or `dummy`/`fallback` mode. `RTDETRDetector` and `Mask2FormerSegmenter` are designed as drop-in wrappers using OpenCV heuristics until custom detector/segmenter weights and inference code are plugged in. `TomatoDiseaseClassifier` automatically switches to `trained` mode once `backend/model_weights/tomato_resnet18_best.pth` is present.

---

## Project Structure

```text
.
├── README.md
├── .gitignore
├── Leaf Detection, Segmentation, Model .ipynb
├── backend/
│   ├── main.py                  # FastAPI app, endpoints (/health, /detect, /detect-batch)
│   ├── train_classifier.py      # PyTorch ResNet18 training & evaluation CLI
│   ├── requirements.txt         # Backend Python dependencies
│   ├── data/
│   │   └── disease_info.json    # Structured remedies & fertilizer guidance (10 classes)
│   ├── model/
│   │   ├── disease_classifier.py  # ResNet18 loader, transforms & inference
│   │   ├── labels.py              # Dataset folder ↔ display name mappings
│   │   ├── mask2former.py         # Segmentation wrapper (with OpenCV fallback)
│   │   └── rtdetr.py              # Detection wrapper (with OpenCV fallback)
│   ├── model_weights/           # Local checkpoint storage (*.pth ignored by Git)
│   ├── results/                 # Generated overlay images (ignored by Git)
│   ├── uploads/                 # Uploaded input images (ignored by Git)
│   └── utils/
│       ├── preprocess.py        # Image validation, I/O & cropping helpers
│       ├── segment.py           # Result overlay rendering & heuristic fallback
│       └── severity.py          # Infected-pixel percentage & severity levels
└── frontend/
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── vite.config.js
    └── src/
        ├── api.js               # Axios client (VITE_API_BASE_URL)
        ├── App.jsx
        ├── main.jsx
        ├── styles.css
        ├── components/
        │   ├── Result.jsx       # Results & remedy cards
        │   └── Upload.jsx       # File upload & preview panel
        └── pages/
            └── Home.jsx         # Main application page
```

---

## Supported Classes & Dataset

This project uses a **PlantVillage-style tomato leaf dataset** organized into 10 class folders (**16,012 images** total). Raw image folders (`Tomato_*/`) and trained checkpoints (`*.pth`, `*.pt`) are excluded from Git via `.gitignore` to keep the repository lightweight.

| Dataset Folder | Display Label | Images |
| --- | --- | ---: |
| `Tomato_Bacterial_spot` | Bacterial Spot | 2,127 |
| `Tomato_Early_blight` | Early Blight | 1,000 |
| `Tomato_healthy` | Healthy | 1,591 |
| `Tomato_Late_blight` | Late Blight | 1,909 |
| `Tomato_Leaf_Mold` | Leaf Mold | 952 |
| `Tomato_Septoria_leaf_spot` | Septoria Leaf Spot | 1,771 |
| `Tomato_Spider_mites_Two_spotted_spider_mite` | Spider Mites (Two-Spotted Spider Mite) | 1,676 |
| `Tomato__Target_Spot` | Target Spot | 1,404 |
| `Tomato__Tomato_mosaic_virus` | Tomato Mosaic Virus | 373 |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | Tomato Yellow Leaf Curl Virus | 3,209 |
| **Total** | **10 Classes** | **16,012** |

---

## Severity Classification

Severity is computed in `backend/utils/severity.py` from the binary disease mask:

```python
severity_percentage = (disease_pixels / total_pixels) * 100
```

| Severity Percentage | Level |
| --- | --- |
| Healthy override triggered | `Healthy` |
| `< 10%` | `Low` |
| `10% – < 30%` | `Medium` |
| `>= 30%` | `High` |

---

## Getting Started

### Prerequisites

- **Python** 3.10+
- **Node.js** 18+ and **npm**
- *(Optional)* CUDA-capable GPU for faster PyTorch training/inference

### 1. Run the Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

The API runs at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### 2. Run the Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

*(If PowerShell blocks `npm`, use `npm.cmd` or `cmd /c npm install && cmd /c npm run dev`.)*

To point the frontend to a different backend URL, set:

```text
VITE_API_BASE_URL=http://your-host:8000
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Welcome message and endpoint summary |
| `GET` | `/health` | Service status and active mode (`dummy`/`real`, `fallback`/`trained`) for each pipeline stage |
| `POST` | `/detect` | Upload a single image (`image` multipart field) for disease analysis |
| `POST` | `/detect-batch` | Upload one or more images (`images` multipart field) for batch analysis |

### Sample Response (`POST /detect`)

```json
{
  "uploaded_filename": "leaf.jpg",
  "disease": "Early Blight",
  "confidence": 0.89,
  "severity_percentage": 18.42,
  "severity_level": "Medium",
  "precaution": "...",
  "organic_remedy": "...",
  "chemical_remedy": "...",
  "fertilizer_advice": "...",
  "segmented_image": "http://127.0.0.1:8000/results/...",
  "original_image": "http://127.0.0.1:8000/uploads/...",
  "leaf_confidence": 0.91,
  "segmentation_confidence": 0.84,
  "prediction_source": "trained_classifier",
  "disease_pixels": 9210,
  "total_pixels": 50000
}
```

---

## Training the Classifier

Place the 10 PlantVillage-style `Tomato_*` class folders in the project root (or pass `--data-dir`), then run from `backend/`:

```powershell
python train_classifier.py --epochs 8 --batch-size 16
```

### Common CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--data-dir` | Project root | Path containing the `Tomato_*` class folders |
| `--epochs` | `8` | Number of training epochs |
| `--batch-size` | `16` | Mini-batch size |
| `--image-size` | `224` | Input resize dimension |
| `--learning-rate` | `1e-3` | Initial AdamW learning rate |
| `--weight-decay` | `1e-4` | AdamW weight decay |
| `--train-ratio` | `0.7` | Fraction of images per class used for training |
| `--val-ratio` | `0.15` | Fraction of images per class used for validation (remainder is test) |
| `--max-images-per-class` | `None` | Optional cap per class (useful for quick smoke tests) |
| `--no-pretrained` | `False` | Train ResNet18 from scratch instead of ImageNet weights |
| `--checkpoint-path` | `model_weights/tomato_resnet18_best.pth` | Output path for the best checkpoint |

After training completes, restart the backend — it automatically detects `backend/model_weights/tomato_resnet18_best.pth` and enables trained-classifier inference. Metrics are saved next to the checkpoint as `*_metrics.json`.

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, PyTorch, Torchvision (ResNet18), OpenCV, Pillow, NumPy
- **Frontend:** React 18, Vite 6, Axios
- **ML / Experimentation:** Jupyter Notebook, PlantVillage Tomato Dataset (10 classes, 16,012 images)
