import base64
from io import BytesIO
from PIL import Image, ImageDraw

def annotate(image, detections):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for d in detections:
        x1,y1,x2,y2 = d["bbox"]
        color = "#24c6ae" if d["class_name"] not in {"pedestrian","people"} else "#ffb55a"
        draw.rectangle((x1,y1,x2,y2), outline=color, width=max(2,canvas.width//600))
        label = f'{d["class_name"]} {d["confidence"]:.2f}'
        x,y = max(0,x1), max(0,y1-12)
        bounds = draw.textbbox((x,y),label)
        draw.rectangle(bounds,fill="#132235")
        draw.text((x,y),label,fill="white")
    return canvas

def jpeg_base64(image):
    buffer = BytesIO()
    image.save(buffer,format="JPEG",quality=88)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
