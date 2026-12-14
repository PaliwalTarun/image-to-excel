"""FastAPI backend for converting table images into Excel (.xlsx) files."""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from config import SUPPORTED_OCR_LANGS, get_settings
from converter import (
    convert_image_bytes_to_xlsx,
    convert_pdf_bytes_to_xlsx,
    remove_file_quietly,
    validate_ocr_lang,
)
from image_utils import (
    inspect_pdf,
    is_pdf_upload,
    preprocess_image,
    read_upload_limited,
    validate_upload_metadata,
)
from rate_limiter import SlidingWindowRateLimiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("img2excel.api")

_settings = get_settings()
_rate_limiter = SlidingWindowRateLimiter(
    max_requests=_settings.rate_limit_per_min,
    window_seconds=60,
)
_conversion_semaphore = threading.Semaphore(_settings.max_concurrent_jobs)

app = FastAPI(
    title="Image & PDF to Excel API",
    version="1.1.0",
    description=(
        "Detects tables in uploaded images (JPG/PNG/WebP) and PDFs using "
        "img2table + RapidOCR/Tesseract/PdfOCR and returns .xlsx."
    ),
)


def _get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        first_ip = forwarded_for.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _build_download_filename(upload_filename: str | None) -> str:
    if not upload_filename:
        return "converted.xlsx"
    stem = Path(upload_filename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return f"{safe_stem or 'converted'}.xlsx"


@app.get("/")
def health() -> dict[str, str]:
    """Wake-up and liveness check endpoint."""
    return {"status": "ok"}


@app.get("/languages")
def list_languages() -> dict[str, object]:
    """Return configured default OCR language and supported language codes."""
    settings = get_settings()
    return {
        "default": settings.default_ocr_lang,
        "supported": SUPPORTED_OCR_LANGS,
    }


@app.post("/convert")
async def convert(
    request: Request,
    file: UploadFile = File(...),
    borderless: bool = Query(default=False, description="Enable borderless table detection"),
    lang: str | None = Query(
        default=None,
        description="Optional OCR language code(s), e.g. 'eng' or 'eng+hin'",
    ),
) -> FileResponse:
    """Convert an uploaded table image (JPG/PNG/WebP) or PDF (max 8 MB) to an .xlsx file."""
    settings = get_settings()
    client_ip = _get_client_ip(request)
    allowed, retry_after = _rate_limiter.is_allowed(client_ip)
    if not allowed:
        logger.warning("Rate limit exceeded on /convert")
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute and try again.",
            headers={"Retry-After": str(retry_after)},
        )

    effective_lang = validate_ocr_lang(lang if lang is not None else settings.default_ocr_lang)
    validate_upload_metadata(file.filename, file.content_type)

    start = time.perf_counter()
    try:
        raw_bytes = await read_upload_limited(file, settings.max_upload_bytes)
    finally:
        await file.close()

    if is_pdf_upload(file.filename, file.content_type, raw_bytes):
        page_has_text = inspect_pdf(raw_bytes, max_pages=settings.max_pdf_pages)
        pdf_bytes = raw_bytes
        del raw_bytes

        def _run_pdf_job() -> tuple[str, int, bool]:
            with _conversion_semaphore:
                return convert_pdf_bytes_to_xlsx(
                    pdf_bytes=pdf_bytes,
                    page_has_text=page_has_text,
                    borderless=borderless,
                    lang=effective_lang,
                    min_confidence=settings.ocr_min_confidence,
                    engine_pref=settings.ocr_engine,
                )

        try:
            out_path, table_count, used_borderless = await run_in_threadpool(_run_pdf_job)
        finally:
            del pdf_bytes
            gc.collect()

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "Converted pdf pages=%d lang=%s borderless_req=%s borderless_used=%s tables=%d elapsed_ms=%.1f",
            len(page_has_text),
            effective_lang,
            borderless,
            used_borderless,
            table_count,
            elapsed_ms,
        )
    else:
        processed_bytes, dims = preprocess_image(
            raw_bytes,
            max_side=settings.max_image_side,
            min_side=settings.min_image_side,
            target_upscale_side=settings.target_upscale_side,
            max_pixels=settings.max_image_pixels,
        )
        del raw_bytes

        def _run_image_job() -> tuple[str, int, bool]:
            with _conversion_semaphore:
                return convert_image_bytes_to_xlsx(
                    image_bytes=processed_bytes,
                    borderless=borderless,
                    lang=effective_lang,
                    min_confidence=settings.ocr_min_confidence,
                    engine_pref=settings.ocr_engine,
                )

        try:
            out_path, table_count, used_borderless = await run_in_threadpool(_run_image_job)
        finally:
            del processed_bytes
            gc.collect()

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "Converted image dims=%dx%d lang=%s borderless_req=%s borderless_used=%s tables=%d elapsed_ms=%.1f",
            dims[0],
            dims[1],
            effective_lang,
            borderless,
            used_borderless,
            table_count,
            elapsed_ms,
        )

    download_name = _build_download_filename(file.filename)
    return FileResponse(
        out_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=download_name,
        background=BackgroundTask(remove_file_quietly, out_path),
    )
