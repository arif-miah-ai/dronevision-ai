from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/inference.json").read_text())
CLASSES = {int(k): v for k,v in json.loads((ROOT / "configs/classes.json").read_text()).items()}
MODEL_PATH = ROOT / CONFIG["model_path"]
METRICS = json.loads((ROOT / "results/metrics.json").read_text())
API_KEY = os.getenv("DRONE_API_KEY", "")
