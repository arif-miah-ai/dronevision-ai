from collections import Counter

VEHICLES = {"bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"}
PEOPLE = {"pedestrian", "people"}

def summarize(detections):
    counts = Counter(d["class_name"] for d in detections)
    return {
        "total_objects": len(detections),
        "total_vehicles": sum(counts[c] for c in VEHICLES),
        "total_people": sum(counts[c] for c in PEOPLE),
        "class_counts": dict(sorted(counts.items())),
    }
