# ============================================================
# ocr.py
# Purpose: Turn a page image into plain text so the page can be
#          indexed and searched. (Answering is still done by
#          Qwen2-VL looking at the image, not by this text.)
# ============================================================

import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rapidocr import RapidOCR

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The OCR engine is created once and reused (like the Qwen2-VL model).
_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    if _engine is None:
        _engine = RapidOCR()
    return _engine


def extract_text(image):
    """
    Accepts a file path (str or Path) or a PIL image.
    Returns all text found on the page, one detected line per row.
    Returns an empty string if no text is found.
    """
    if isinstance(image, (str, Path)):
        image = Image.open(image)

    # Convert to RGB so grayscale scans and colour images behave the same
    array = np.array(image.convert("RGB"))

    # One OCR call at a time (the web server may handle uploads in parallel)
    with _engine_lock:
        result = get_engine()(array)

    lines = result.txts  # None when nothing is detected
    if not lines:
        return ""
    return "\n".join(lines)


# Manual test: python src/ocr.py [optional path to an image]
if __name__ == "__main__":
    default_image = PROJECT_ROOT / "data" / "processed" / "images" / "val_0.png"
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_image

    start = time.time()
    get_engine()
    print(f"Engine loaded in {time.time() - start:.1f}s")

    start = time.time()
    text = extract_text(image_path)
    print(f"OCR took {time.time() - start:.1f}s")
    print(f"Lines found: {len(text.splitlines())}")
    print("-" * 40)
    print(text)