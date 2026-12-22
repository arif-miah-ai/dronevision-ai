from threading import Lock
from time import perf_counter
from src.config import CONFIG, CLASSES, MODEL_PATH

class Detector:
    def __init__(self, model_path=MODEL_PATH):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(CONFIG["threads"])
        self.model = YOLO(str(model_path))
        names = self.model.names
        if dict(names) != CLASSES:
            raise RuntimeError("Checkpoint class mapping does not match configs/classes.json.")
        self.lock = Lock()

    def predict(self, image, confidence, iou):
        start = perf_counter()
        with self.lock:
            result = self.model.predict(image, imgsz=CONFIG["imgsz"], conf=confidence,
                iou=iou, max_det=CONFIG["max_det"], device="cpu", verbose=False)[0]
            detections = []
            for box, cls, conf in zip(result.boxes.xyxy.cpu().tolist(),
                                      result.boxes.cls.cpu().tolist(),
                                      result.boxes.conf.cpu().tolist()):
                cls = int(cls)
                detections.append({"class_id":cls,"class_name":CLASSES[cls],
                    "confidence":round(float(conf),5),"bbox":[round(float(x),2) for x in box]})
        return detections, round((perf_counter()-start)*1000,2)

_load_lock = Lock()
_detector = None

def get_detector():
    global _detector
    with _load_lock:
        if _detector is None:
            _detector = Detector()
        return _detector
