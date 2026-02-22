"""
Extract embedded metadata from Gemini-generated PNG images.
Set IMAGE_PATH in the main block and run: python extract_metadata.py
"""

from pathlib import Path

from PIL import Image
from PIL import PngImagePlugin


def extract_metadata(image_path: str) -> dict | None:
    """
    Extract text metadata embedded in a PNG file (e.g. from Gemini image generation).

    Returns:
        Dict of metadata key-value pairs, or None if no metadata found.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {image_path}")
    if path.suffix.lower() != ".png":
        return None

    with Image.open(image_path) as img:
        metadata = {}
        if getattr(img, "text", None):
            metadata = dict(img.text)
        if not metadata:
            with open(image_path, "rb") as f:
                png = PngImagePlugin.PngImageFile(f)
                if getattr(png, "text", None):
                    metadata = dict(png.text)
    return metadata if metadata else None


if __name__ == "__main__":
    # Set the image path here
    IMAGE_PATH = "C:\Moonraft\gemini api\output\gemini_gen_20260219_133455_180175_000.png"

    meta = extract_metadata(IMAGE_PATH)
    if meta:
        for key, value in meta.items():
            print(f"{key}: {value}")
    else:
        print("No embedded metadata found.")
