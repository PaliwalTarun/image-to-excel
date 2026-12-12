"""Runtime configuration for the Image to Excel backend."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Curated global language packs installed in backend/Dockerfile.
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


@dataclass(frozen=True)
class Settings:
    default_ocr_lang: str
    max_upload_bytes: int
    max_image_side: int
    max_image_pixels: int
    rate_limit_per_min: int
    max_concurrent_jobs: int


def get_settings() -> Settings:
    """Read configuration from environment variables with safe defaults."""
    return Settings(
        default_ocr_lang=(os.getenv("OCR_LANG", "eng").strip() or "eng"),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024))),
        max_image_side=int(os.getenv("MAX_IMAGE_SIDE", "2000")),
        max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "40000000")),
        rate_limit_per_min=max(1, int(os.getenv("RATE_LIMIT_PER_MIN", "20"))),
        max_concurrent_jobs=max(1, int(os.getenv("MAX_CONCURRENT_JOBS", "1"))),
    )
