# DroneVision AI
### End-to-end aerial traffic object detection and analytics

Built by **Arif Miah** · Python · YOLO11n · FastAPI · Streamlit · Docker

DroneVision AI is an aerial imagery research prototype that detects ten VisDrone object classes and estimates vehicle and people counts from a single image. The API runs CPU inference and the dashboard provides annotated images, class distributions, bounding boxes and downloadable reports.

> V1 is a baseline, not a validated operational traffic monitoring system. Small and crowded objects are frequently missed. Counts are per-image detections, not unique tracked vehicles or people.

## Architecture

```text
Image upload -> Streamlit -> HTTP multipart -> FastAPI
                                           -> YOLO11n CPU
                                           -> counts + bounding boxes + JPEG
             <- analytics, CSV, JSON, annotated image
```

The frontend uses only HTTP requests: PyTorch and Ultralytics are installed only in the backend. This keeps Streamlit Community Cloud lightweight.

## Model and dataset

- Dataset: [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset)
- Training: 2,000-image subset, 20 epochs, 640 resolution, AdamW, Google Colab T4.
- Checkpoint: actual V1 best.pt from the supplied training archive (best epoch 19).
- Classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
- Validation (epoch 19): precision 33.47%, recall 25.48%, mAP50 21.84%, mAP50–95 11.98%.
- Test mAP50 18.3% (rounded, read from supplied test PR SVG). Other test headline metrics were not supplied and remain null in metrics.json.
- Training history and plots are included. The original dataset and last.pt are not required for local inference.
- Model bundle integrity verified; real inference has not been run in the build environment.

## 1. Local setup (Windows, Anaconda Prompt)

Extract this ZIP, open an Anaconda Prompt in the extracted project folder (the directory containing app.py and Dockerfile). Python 3.12 is recommended. On your 4 GB laptop, close other heavy applications and use CPU, one worker.

```bat
conda create -n dronevision-ai python=3.12 -y
conda activate dronevision-ai
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-api.txt
python -m pip install -r requirements.txt
python -m pip install -r requirements-test.txt
code .
```

The Ultralytics pin is the training-log version 8.4.253. If the installer cannot find it or reports a Torch compatibility problem, preserve the checkpoint and share the error; do not randomly downgrade the model loader. The CPU wheel installation needs internet access and disk space. If code is not on PATH, open the folder with VS Code's File > Open Folder. Select the dronevision-ai interpreter in VS Code.

```bat
python -m unittest discover -s tests -v
```

Optional real model smoke test (use your own authorized aerial image):
```bat
python -m scripts.smoke_test "C:\path\to\your_image.jpg"
```

## 2. Run FastAPI

Terminal 1 (activated environment, project root):

```bat
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs and test POST /predict with an image. The checkpoint loads on the first prediction. /health checks checkpoint-file presence, not successful inference.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | API overview |
| GET | /health | Check checkpoint file exists |
| GET | /model-info | Architecture, inference size and evaluation |
| GET | /classes | Class mapping |
| POST | /predict | Multipart image + confidence + iou, returns detections and annotated image |
| POST | /count | Same detections/counts without image payload |

POST upload field: file; optional form fields: confidence (default .25), iou (default .7). JPEG, PNG or WebP, max 8 MB and 16 million pixels. Configure DRONE_API_KEY to require the X-API-Key request header on inference endpoints.

## 3. Run Streamlit

Terminal 2 (activate the same environment):

```bat
conda activate dronevision-ai
python -m streamlit run app.py
```

Open http://localhost:8501. The default API URL is http://127.0.0.1:8000. Upload your own image and click Run detection. Adjust the threshold and download the output files. Both terminals must stay running.

## 4. Docker (optional; use a machine with adequate memory)

Docker Desktop must be installed and running. Local native execution is recommended on 4 GB RAM.

```bash
docker compose up --build
```

Open localhost:8000/docs and localhost:8501. Both containers use CPU. Stop with docker compose down. To run API only: docker build -t dronevision-api . then docker run --rm -p 8000:8000 dronevision-api

## 5. GitHub

Review dataset and model license obligations before publishing model weights or images. Create a **private** repository initially called dronevision-ai. In the project root, run:

```bash
git init
git add .
git commit -m "Initial DroneVision AI baseline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/dronevision-ai.git
git push -u origin main
```

The checkpoint is only ~5.48 MB and can use normal Git. Dataset-derived sample images and batch previews are ignored by default; leave them private unless you have permission. Do not commit .env, tokens or .streamlit/secrets.toml. GitHub Actions runs the lightweight mock-based tests. After real local and deployment smoke tests, create a v1.0.0 GitHub release and add your live links.

## 6. Render API deployment

1. Open https://dashboard.render.com and connect your GitHub account.
2. Select New > Web Service, then the repository, branch main.
3. Choose Docker runtime and the root Dockerfile. The CMD uses 0.0.0.0 and Render PORT automatically. Alternatively, create a Blueprint from render.yaml.
4. Use DRONE_API_KEY as an environment variable: generate your own strong value locally with python -c "import secrets; print(secrets.token_urlsafe(32))". A Blueprint generates it automatically.
5. Set /health as the health-check path. Deploy, then open the assigned URL /health and /docs.
6. Test an authenticated prediction with X-API-Key via Swagger or the frontend before marking deployment successful.

Render free instances have a small memory limit (512 MB). CPU PyTorch/Ultralytics may exceed that limit during inference, even if /health succeeds. Cold starts may cause slow requests. If inference fails due to RAM, inspect Render logs; use a suitable higher-memory instance or export the model to a lighter inference runtime in a later optimization step. This project does not promise successful free-tier inference. See https://render.com/docs/web-services and https://render.com/pricing.

## 7. Streamlit Community Cloud

1. Open https://share.streamlit.io and connect GitHub.
2. Deploy the same repository, main branch, entrypoint app.py.
3. In Advanced settings select Python 3.12, and add secrets:

```toml
DRONE_API_URL = "https://YOUR-RENDER-SERVICE.onrender.com"
DRONE_API_KEY = "YOUR_RENDER_API_KEY"
```

4. Deploy and test the entire upload → API → visualization flow.
5. Add the actual frontend and backend URLs to this README after the service is live.

The root requirements.txt contains frontend packages only. See https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management.

## 8. V2 model upgrade

Keep a backup of the current checkpoint/configs/results. Replace models/best.pt after checking its class mapping, change model_version and image size in configs/inference.json, update evaluation metadata and results/training/results.csv, run tests and the real image smoke test, then push the new version. Do not associate V1 evaluation metrics with V2 weights. The dashboard expects the same metrics JSON schema and CSV metric columns.

## Tests and limitations

- API and image processing covered by 10 lightweight unit/integration tests (inference mocked).
- Real CPU inference, Streamlit UI runtime, Docker image build, GitHub CI, and live deployment still need to be run on the target environment.
- No tracking, video analysis, calibrated traffic counts or real-time SLA.
- API key is optional for local development, recommended for deployment; this is a prototype without rate limiting.
- Dataset licensing terms are not clearly stated in the original VisDrone repository; check permission before commercial use or redistribution. Review Ultralytics model/software licensing (https://www.ultralytics.com/license) before public distribution or commercial use. No new license is asserted over third-party data or weights.

## Author

Arif Miah — AI / ML Engineering Portfolio  
GitHub: https://github.com/arif-miah-ai
