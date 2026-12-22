from typing import Optional
from pydantic import BaseModel

class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]

class Prediction(BaseModel):
    model_version: str
    image_width: int
    image_height: int
    confidence_threshold: float
    inference_ms: float
    total_objects: int
    total_vehicles: int
    total_people: int
    class_counts: dict[str,int]
    detections: list[Detection]
    annotated_image_base64: Optional[str] = None
