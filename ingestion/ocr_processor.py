# ingestion/ocr_processor.py

from __future__ import annotations

import os
from pathlib import Path
from PIL import Image


class OCRProcessor:
    """
    Safe, Non-Blocking OCR Processor.
    Attempts OCR extraction using locally available engines without network stalls:
    1. EasyOCR (only if local models exist in cache)
    2. Graceful fallback preserving image metadata and structural info
    """

    def __init__(self):
        self.engine = None
        self.reader = None
        self._init_engine()

    def _init_engine(self):
        # Check if EasyOCR models are present locally
        model_dir = Path(os.path.expanduser("~/.EasyOCR/model"))
        has_easyocr_models = (
            model_dir.exists()
            and any(f.suffix == ".pth" for f in model_dir.iterdir() if f.is_file())
        )

        if has_easyocr_models:
            try:
                import easyocr
                self.reader = easyocr.Reader(
                    ["en"],
                    gpu=False,
                    download_enabled=False,
                    verbose=False,
                )
                self.engine = "easyocr"
                return
            except Exception as e:
                print(f"[OCRProcessor] EasyOCR initialization skipped: {e}")

        # Fallback engine (zero network dependencies, instantaneous)
        self.engine = "fallback"

    def extract_text(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            return ""

        if self.engine == "easyocr" and self.reader is not None:
            try:
                results = self.reader.readtext(image_path)
                lines = [r[1] for r in results if r and len(r) > 1 and r[1]]
                if lines:
                    return "\n".join(lines).strip()
            except Exception as e:
                print(f"[OCRProcessor] EasyOCR extraction error: {e}")

        # Fallback: inspect image properties and generate clean descriptor
        try:
            with Image.open(image_path) as img:
                w, h = img.size
                fmt = img.format or "IMAGE"
                return (
                    f"[Multimodal Image Document: {os.path.basename(image_path)} | "
                    f"Format: {fmt} | Resolution: {w}x{h} px]"
                )
        except Exception:
            return f"[Multimodal Image Document: {os.path.basename(image_path)}]"
