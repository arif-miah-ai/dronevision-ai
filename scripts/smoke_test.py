"""Run from project root: python -m scripts.smoke_test IMAGE_PATH"""
import sys
from pathlib import Path
from src.inference import get_detector
from src.preprocessing import decode_image
from src.counting import summarize
from src.config import CONFIG
from src.visualization import annotate

if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Usage: python -m scripts.smoke_test IMAGE_PATH")
    image=decode_image(Path(sys.argv[1]).read_bytes())
    d,t=get_detector().predict(image,CONFIG["confidence"],CONFIG["iou"])
    print(summarize(d), "Inference ms:",t)
    annotate(image,d).save("smoke_prediction.jpg")
