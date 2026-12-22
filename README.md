<div align="center">

# 🚁 DroneVision AI

### Aerial Traffic Object Detection & Vehicle Counting

An end-to-end computer vision application that turns drone imagery into annotated detections, vehicle counts and downloadable analytics using YOLO11n, FastAPI and Streamlit.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO11n-Detection-6C48FF)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![CI](https://github.com/arif-miah-ai/dronevision-ai/actions/workflows/ci.yml/badge.svg)

[**Live Dashboard**](https://dronevision-ai-p.streamlit.app/) · [**Live API**](https://dronevision-ai.onrender.com/) · [**Swagger Docs**](https://dronevision-ai.onrender.com/docs) · [**Health Check**](https://dronevision-ai.onrender.com/health)

</div>

---

## Overview

DroneVision AI demonstrates a complete machine learning workflow: dataset preparation, transfer learning, model evaluation, CPU inference, REST API development, interactive analytics, automated tests and cloud deployment.

The application detects objects in aerial road images, estimates vehicle and pedestrian counts, visualizes confidence scores and bounding boxes, and exports the results for further analysis.

> **Research prototype:** V1 is a lightweight baseline. Small, occluded and crowded objects may be missed or misclassified. Detected counts are estimates for a single image, not verified traffic statistics or unique vehicle tracks.

## Live application — real screenshots

All screenshots below are the actual application and API interface captured during project testing, stored in this repository.

### 1. Detection workspace

Upload a JPG, PNG or WebP image, adjust confidence and NMS IoU thresholds, and check the backend connection.

![DroneVision AI dashboard and image uploader](screenshort/Screenshot%202026-12-22%20172516.png)

### 2. Original image vs. model prediction

The dashboard displays the original aerial image beside the annotated YOLO output with class names and confidence scores.

![Real aerial traffic prediction with bounding boxes](screenshort/predication-image.png)

**Observed example — one image**

| Metric | Actual displayed output |
|---|---:|
| Detected objects | 38 |
| Detected vehicles | 38 |
| Detected people | 0 |
| Reported inference time | 1,008 ms |

These are results for the displayed image, not dataset-level accuracy or a guaranteed latency benchmark. Zero detected people does not establish that no people are present.

### 3. Detection analytics and downloadable reports

![Actual class distribution, detection details and export controls](screenshort/perfomance-image.png)

The application reports class-wise counts, object confidence, bounding box coordinates and download options for annotated images, CSV detections and JSON reports.

## Key features

- **10-class aerial object detection** powered by a trained YOLO11n checkpoint.
- **Image-based traffic analysis** with estimated vehicle and people counts.
- **Interactive confidence and IoU controls** for adjusting detection output.
- **Visual comparison** of original and annotated images.
- **Analytics and reports** including class distribution, bounding boxes, confidence and CSV/JSON export.
- **FastAPI backend** exposing six REST endpoints with optional API-key authentication.
- **Lightweight Streamlit frontend** separated from the model runtime by HTTP requests.
- **Cloud deployment** via Render and Streamlit Community Cloud.
- **Docker and automated testing** with GitHub Actions configuration.

## System architecture

```mermaid
flowchart LR
    A[Image upload] --> B[Streamlit dashboard]
    B -->|Multipart HTTP request| C[FastAPI on Render]
    C --> D[Image validation and preprocessing]
    D --> E[YOLO11n CPU inference]
    E --> F[Bounding boxes and class counts]
    F --> G[Annotated JPEG and JSON]
    G --> B
    B --> H[Analytics and CSV / JSON / image export]
```

The frontend is deployed independently and does not require PyTorch. The backend loads the trained checkpoint on demand and serializes model inference.

## Dataset and model training

| Item | Configuration |
|---|---|
| Dataset | [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) |
| Task | Multi-class object detection |
| Training images used in V1 | 2,000 of 6,471 available |
| Validation images | 548 |
| Test images | 1,610 |
| Model | YOLO11n, transfer learning |
| Training epochs | 20 |
| Best epoch | 19 |
| Image size | 640 × 640 |
| Batch size | 8 |
| Optimizer | AdamW |
| Training environment | Google Colab, Tesla T4 |
| Checkpoint | [models/best.pt](models/best.pt) (~5.48 MB) |

<details>
<summary><strong>Supported object classes</strong></summary>

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | Pedestrian | 5 | Truck |
| 1 | People | 6 | Tricycle |
| 2 | Bicycle | 7 | Awning-tricycle |
| 3 | Car | 8 | Bus |
| 4 | Van | 9 | Motor |

</details>

## Model evaluation

### Validation performance — best epoch 19

| Metric | Result |
|---|---:|
| Precision | 33.47% |
| Recall | 25.48% |
| mAP@0.50 | 21.84% |
| mAP@0.50:0.95 | 11.98% |

The held-out test PR curve reports **mAP@0.50 = 18.3%** (rounded). Other headline test metrics were not available in the supplied evaluation report; they are intentionally left unreported.

### Training history and held-out evaluation

| Training curves | Test precision–recall curve |
|---|---|
| ![Training history](results/training/results.svg) | ![Test precision recall curve](results/test_evaluation/BoxPR_curve.svg) |

Additional evaluation artifacts: [training results CSV](results/training/results.csv), [metrics JSON](results/metrics.json), [normalized test confusion matrix](results/test_evaluation/confusion_matrix_normalized.svg), [F1-confidence curve](results/test_evaluation/BoxF1_curve.svg).

The V1 results establish a transparent baseline rather than production-grade detection accuracy. Further training on the complete dataset and higher-resolution small-object detection experiments are planned.

## REST API

**Base URL:** `https://dronevision-ai.onrender.com`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Check model-file availability |
| GET | `/model-info` | Model and evaluation metadata |
| GET | `/classes` | Supported object classes |
| POST | `/predict` | Detections, counts and annotated image |
| POST | `/count` | Detections and counts without image payload |

### Swagger interface

![Actual FastAPI Swagger API endpoints](screenshort/swer-1.png)

<details>
<summary>View request and response schemas</summary>

![Actual OpenAPI request and response schemas](screenshort/swer-2.png)

</details>

### Prediction request example

The API accepts a multipart image upload (JPEG, PNG or WebP), with optional `confidence` and `iou` form fields. The configured maximum upload size is 8 MB.

For deployments where API authentication is enabled, send your configured key in the `X-API-Key` header.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@traffic.png" \
  -F "confidence=0.25" \
  -F "iou=0.70"
```

For the cloud deployment, replace the URL with the live API endpoint and supply `-H "X-API-Key: $DRONE_API_KEY"` from your own authorized environment. Never publish the key.

The response includes model version, image dimensions, inference time, detection boxes, confidence scores, class counts and an annotated image encoded as Base64 for `/predict`.

## Technology stack

| Layer | Technologies |
|---|---|
| Model development | Python, PyTorch, Ultralytics YOLO11n |
| Image processing | Pillow, YOLO preprocessing |
| Backend | FastAPI, Pydantic, Uvicorn |
| Dashboard | Streamlit, pandas, Requests |
| Packaging | Docker, Docker Compose |
| Deployment | Render, Streamlit Community Cloud |
| Quality assurance | unittest, FastAPI TestClient, GitHub Actions |
| Training | Google Colab |

## Project structure

```text
dronevision-ai/
├── api/                         # REST endpoints and schemas
│   ├── main.py
│   ├── schemas.py
│   └── dependencies.py
├── src/                         # Inference and image-processing logic
│   ├── config.py
│   ├── inference.py
│   ├── preprocessing.py
│   ├── counting.py
│   └── visualization.py
├── models/
│   └── best.pt                  # Trained V1 checkpoint
├── configs/
│   ├── classes.json
│   └── inference.json
├── results/                     # Evaluation metrics and plots
├── screenshort/                 # Actual application screenshots
├── notebooks/                   # Training provenance
├── scripts/
│   └── smoke_test.py
├── tests/
├── docs/
├── .github/workflows/ci.yml
├── .streamlit/
├── app.py                       # Streamlit frontend
├── requirements.txt
├── requirements-api.txt
├── requirements-test.txt
├── Dockerfile
├── Dockerfile.streamlit
├── compose.yaml
├── render.yaml
└── README.md
```

## Getting started locally

### 1. Clone and create a Python environment

```bash
git clone https://github.com/arif-miah-ai/dronevision-ai.git
cd dronevision-ai
conda create -n dronevision-ai python=3.12 -y
conda activate dronevision-ai
```

### 2. Install CPU-compatible dependencies

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-api.txt
python -m pip install -r requirements.txt
python -m pip install -r requirements-test.txt
```

The trained checkpoint is included; no dataset download or GPU is needed for inference.

### 3. Start the backend

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [local Swagger documentation](http://127.0.0.1:8000/docs).

### 4. Start the dashboard in a second terminal

```bash
conda activate dronevision-ai
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Keep the backend running.

For an optional standalone smoke test:

```bash
python -m scripts.smoke_test path/to/traffic.jpg
```

A Bangla setup guide is available in [docs/START_HERE_BANGLA.md](docs/START_HERE_BANGLA.md).

## Docker and cloud deployment

### Docker Compose

```bash
docker compose up --build
```

| Service | Local address |
|---|---|
| Backend | http://localhost:8000/docs |
| Frontend | http://localhost:8501 |

Stop both containers with `docker compose down`.

### Hosted services

| Service | Platform | Link |
|---|---|---|
| Frontend | Streamlit Community Cloud | [Open application](https://dronevision-ai-p.streamlit.app/) |
| Backend | Render (Docker) | [Open FastAPI](https://dronevision-ai.onrender.com/) |
| API documentation | Swagger | [Open docs](https://dronevision-ai.onrender.com/docs) |

The Render service uses the root Dockerfile and listens on the configured `PORT`. Use `/health` for its health check. Set `DRONE_API_KEY` in Render's Environment settings. In Streamlit Community Cloud, set the following in App Settings → Secrets:

```toml
DRONE_API_URL = "https://dronevision-ai.onrender.com"
DRONE_API_KEY = "YOUR_AUTHORIZED_RENDER_KEY"
```

Do not commit actual credentials. Public cloud free-tier instances may experience cold starts, memory constraints and slower inference. A successful health check verifies model-file presence, not prediction readiness.

## Testing and quality assurance

```bash
python -m unittest discover -s tests -v
```

**Verified local result: 10 tests passed.** The tests cover API routes, image validation, authentication, counting, annotation and mock-based inference responses. The actual checkpoint was separately loaded and real image predictions were exported successfully during local testing. The screenshots above document the application and its observed inference output.

GitHub Actions automates the lightweight tests on pushes and pull requests. Docker build and Render startup were completed successfully; the hosted frontend and API have been deployed.

## Limitations and future development

- V1 was trained on a subset of the full dataset and has limited recall and small-object accuracy.
- Per-image counts are not multi-frame tracking or calibrated ground-truth traffic measurements.
- Performance and latency depend on image conditions and hosting resources.
- Future experiments: full-data fine-tuning, higher input resolution, class imbalance analysis, ONNX-based CPU optimization, video tracking and improved evaluation.

## Dataset, model and image usage

The dataset is credited to the [VisDrone research team](https://github.com/VisDrone/VisDrone-Dataset). Review the dataset's applicable usage terms and [Ultralytics licensing](https://www.ultralytics.com/license) before commercial use or redistribution. Images shown in screenshots should be distributed only if the applicable image rights permit it. No new ownership or license is asserted over third-party data, images or weights.

## Author

**Arif Miah** — AI / ML Engineering Portfolio

[GitHub](https://github.com/arif-miah-ai) · [LinkedIn](https://www.linkedin.com/in/arif-miahai/) · [Live Project](https://dronevision-ai-p.streamlit.app/)

---

<div align="center">

Built as an end-to-end AI engineering portfolio project.

</div>
