"""Upload validation, PDF inspection, and memory-safe Pillow preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import pypdfium2
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
_CHUNK_SIZE = 64 * 1024


def validate_upload_metadata(filename: str | None, content_type: str | None) -> None:
    """Validate upload filename extension and MIME content-type when provided."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Only JPG, JPEG, PNG, WebP, and PDF files are supported.",
            )

    if content_type:
        normalized = content_type.split(";")[0].strip().lower()
        if normalized and normalized not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail="Unsupported media type. Only JPG, JPEG, PNG, WebP, and PDF files are supported.",
            )


def is_pdf_upload(filename: str | None, content_type: str | None, raw_bytes: bytes) -> bool:
    """Detect whether the uploaded payload is a PDF by magic bytes, filename, or MIME type."""
    if b"%PDF-" in raw_bytes[:1024]:
        return True
    if filename and Path(filename).suffix.lower() == ".pdf":
        return True
    if content_type:
        normalized = content_type.split(";")[0].strip().lower()
        if normalized in {"application/pdf", "application/x-pdf"}:
            return True
    return False


def inspect_pdf(raw_bytes: bytes, max_pages: int = 10) -> list[bool]:
    """
    Validate PDF header, page count limit, and whether each page contains embedded text.

    Returns a list of booleans (one per page) indicating digital text presence.
    """
    if b"%PDF-" not in raw_bytes[:1024]:
        raise HTTPException(
            status_code=415,
            detail="Invalid PDF file header.",
        )

    doc = None
    try:
        doc = pypdfium2.PdfDocument(input=raw_bytes)
        page_count = len(doc)
        if page_count == 0:
            raise HTTPException(status_code=415, detail="Empty PDF file.")
        if page_count > max_pages:
            raise HTTPException(
                status_code=413,
                detail=f"PDF has too many pages ({page_count}). Maximum supported is {max_pages} pages.",
            )

        page_has_text: list[bool] = []
        for idx in range(page_count):
            page = doc[idx]
            text_page = page.get_textpage()
            try:
                page_has_text.append(text_page.count_chars() > 1)
            finally:
                text_page.close()
                page.close()
        return page_has_text
    except HTTPException:
        raise
    except pypdfium2.PdfiumError as exc:
        raise HTTPException(
            status_code=415,
            detail="Invalid, corrupted, or password-protected PDF file.",
        ) from exc
    finally:
        if doc is not None:
            doc.close()


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks while enforcing the maximum byte limit."""
    chunks: list[bytes] = []
    total = 0

    while True:
        chunk = await upload.read(_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large (max {max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(
            status_code=415,
            detail="Empty upload. Please select a valid JPG, PNG, WebP, or PDF file.",
        )

    return b"".join(chunks)


def preprocess_image(
    raw_bytes: bytes,
    max_side: int = 2000,
    min_side: int = 1200,
    target_upscale_side: int = 1600,
    border_pad: int = 24,
    max_pixels: int = 40_000_000,
) -> tuple[bytes, tuple[int, int]]:
    """
    Verify image format, fix EXIF orientation, composite transparency onto white,
    normalize contrast gently, upscale small images or downscale large ones within
    `max_side`, and add a clean white margin so edge cells aren't clipped.

    Returns (png_bytes, (width, height)).
    """
    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                detected_format = probe.format
                probe.verify()
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=413,
                detail="Image resolution is too large to process safely.",
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise HTTPException(
                status_code=415,
                detail="Invalid or unsupported image file. Only JPG, PNG, and WebP are supported.",
            ) from exc

        if detected_format not in ALLOWED_PIL_FORMATS:
            raise HTTPException(
                status_code=415,
                detail="Unsupported image format. Only JPG, PNG, and WebP are supported.",
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                img = ImageOps.exif_transpose(opened)

                if img.mode in ("RGBA", "LA") or (
                    img.mode == "P" and "transparency" in img.info
                ):
                    rgba = img.convert("RGBA")
                    background = Image.new("RGB", rgba.size, (255, 255, 255))
                    background.paste(rgba, mask=rgba.getchannel("A"))
                    img = background
                elif img.mode != "RGB":
                    img = img.convert("RGB")

                # Gentle normalization improves dim camera photos without distorting clean screenshots.
                img = ImageOps.autocontrast(img, cutoff=0.5)

                pad = max(0, border_pad)
                inner_max = max(64, max_side - 2 * pad)
                width, height = img.size
                long_side = max(width, height)

                if long_side > inner_max:
                    scale = inner_max / float(long_side)
                elif long_side < min_side:
                    scale = min(3.0, min(target_upscale_side, inner_max) / float(long_side))
                else:
                    scale = 1.0

                if scale != 1.0:
                    new_size = (
                        max(1, int(round(width * scale))),
                        max(1, int(round(height * scale))),
                    )
                    img = img.resize(new_size, Image.Resampling.LANCZOS)

                if pad > 0:
                    img = ImageOps.expand(img, border=pad, fill="white")

                out = io.BytesIO()
                img.save(out, format="PNG")
                return out.getvalue(), img.size
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=413,
                detail="Image resolution is too large to process safely.",
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=415,
                detail="Could not decode image data.",
            ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels
