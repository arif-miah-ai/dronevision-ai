import logging
from fastapi import FastAPI, Depends, UploadFile, File, Form, HTTPException
from src.config import CONFIG, CLASSES, MODEL_PATH, METRICS
from src.preprocessing import decode_image, InvalidImage
from src.inference import get_detector
from src.counting import summarize
from src.visualization import annotate, jpeg_base64
from api.schemas import Prediction
from api.dependencies import authorize

log = logging.getLogger(__name__)
app = FastAPI(title="DroneVision AI API", version="1.0.0",
              description="Research prototype for aerial traffic object detection.")

@app.get("/")
def root():
    return {"name":"DroneVision AI","version":"1.0.0","docs":"/docs"}

@app.get("/health")
def health():
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Missing model checkpoint")
    return {"status":"ready_for_load","model_file_present":True}

@app.get("/model-info")
def model_info():
    return {"model":CONFIG["architecture"],"version":CONFIG["model_version"],
            "imgsz":CONFIG["imgsz"],"metrics":METRICS,"device":"cpu"}

@app.get("/classes")
def classes():
    return {"classes":CLASSES}

def run_detection(file, confidence, iou, include_image):
    try:
        if file.content_type not in {"image/jpeg","image/png","image/webp","application/octet-stream"}:
            raise HTTPException(415,"Unsupported file type")
        data = file.file.read(CONFIG["max_upload_mb"] * 1024**2 + 1)
        image = decode_image(data)
        detections, elapsed = get_detector().predict(image, confidence, iou)
        return {"model_version":CONFIG["model_version"],"image_width":image.width,
                "image_height":image.height,"confidence_threshold":confidence,
                "inference_ms":elapsed,**summarize(detections),"detections":detections,
                "annotated_image_base64":jpeg_base64(annotate(image,detections)) if include_image else None}
    except InvalidImage as exc:
        raise HTTPException(400,str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Inference error")
        raise HTTPException(503,"Model inference unavailable. Check server logs.") from exc
    finally:
        file.file.close()

@app.post("/predict", response_model=Prediction, dependencies=[Depends(authorize)])
def predict(file: UploadFile=File(...), confidence: float=Form(0.25,ge=0.01,le=0.99),
            iou: float=Form(0.7,ge=0.05,le=0.95)):
    return run_detection(file,confidence,iou,True)

@app.post("/count", response_model=Prediction, dependencies=[Depends(authorize)])
def count(file: UploadFile=File(...), confidence: float=Form(0.25,ge=0.01,le=0.99),
          iou: float=Form(0.7,ge=0.05,le=0.95)):
    return run_detection(file,confidence,iou,False)
