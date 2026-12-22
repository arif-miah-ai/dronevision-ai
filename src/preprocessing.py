from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError
from src.config import CONFIG

class InvalidImage(ValueError):
    pass

def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > CONFIG["max_upload_mb"] * 1024**2:
        raise InvalidImage("Empty file or image exceeds upload limit.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise InvalidImage("Only JPEG, PNG and WebP are supported.")
            if image.width * image.height > CONFIG["max_pixels"]:
                raise InvalidImage("Image exceeds pixel limit.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid or unreadable image.") from exc
