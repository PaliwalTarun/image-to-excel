"""Runtime configuration for the Image to Excel backend."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Curated global language packs supported by the backend.
SUPPORTED_OCR_LANGS: dict[str, str] = {
    "eng": "English",
    "hin": "Hindi",
    "spa": "Spanish",
    "fra": "French",
    "deu": "German",
    "por": "Portuguese",
    "ara": "Arabic",
    "rus": "Russian",
    "chi_sim": "Chinese (Simplified)",
    "jpn": "Japanese",
    "kor": "Korean",
}

# Languages supported offline by RapidOCR's bundled PP-OCRv6 multilingual ONNX model.
RAPIDOCR_BUNDLED_LANGS: frozenset[str] = frozenset(
    {"eng", "spa", "fra", "deu", "por", "chi_sim", "jpn"}
)


@dataclass(frozen=True)
class Settings:
    default_ocr_lang: str
    ocr_engine: str
    max_upload_bytes: int
    max_pdf_pages: int
    max_image_side: int
    min_image_side: int
    target_upscale_side: int
    ocr_min_confidence: int
    max_image_pixels: int
    rate_limit_per_min: int
    max_concurrent_jobs: int


def get_settings() -> Settings:
    """Read configuration from environment variables with safe defaults."""
    return Settings(
        default_ocr_lang=(os.getenv("OCR_LANG", "eng").strip() or "eng"),
        ocr_engine=(os.getenv("OCR_ENGINE", "auto").strip().lower() or "auto"),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024))),
        max_pdf_pages=max(1, int(os.getenv("MAX_PDF_PAGES", "10"))),
        max_image_side=int(os.getenv("MAX_IMAGE_SIDE", "2000")),
        min_image_side=int(os.getenv("MIN_IMAGE_SIDE", "1200")),
        target_upscale_side=int(os.getenv("TARGET_UPSCALE_SIDE", "1600")),
        ocr_min_confidence=max(0, min(99, int(os.getenv("OCR_MIN_CONFIDENCE", "15")))),
        max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "40000000")),
        rate_limit_per_min=max(1, int(os.getenv("RATE_LIMIT_PER_MIN", "20"))),
        max_concurrent_jobs=max(1, int(os.getenv("MAX_CONCURRENT_JOBS", "1"))),
    )
