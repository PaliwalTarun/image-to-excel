"""Pytest suite for the Image to Excel FastAPI backend."""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from img2table.ocr._types import OCRData, OCRInstance
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

import converter
import main
from image_utils import preprocess_image
from rate_limiter import SlidingWindowRateLimiter


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_sample_table_png(width: int = 820, height: int = 320) -> tuple[bytes, list[dict]]:
    """Generate a bordered 3x3 table PNG and word metadata for deterministic OCR stubbing."""
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(22)

    rows = [
        ["Item", "Qty", "Price"],
        ["Pen", "4", "20"],
        ["Book", "2", "150"],
    ]
    col_x = [40, 320, 540, 780]
    row_h = 70
    top = 40
    word_records: list[dict] = []
    word_id = 1

    for r_idx, row in enumerate(rows):
        y0 = top + r_idx * row_h
        y1 = y0 + row_h
        for c_idx, text in enumerate(row):
            x0, x1 = col_x[c_idx], col_x[c_idx + 1]
            draw.rectangle([x0, y0, x1, y1], outline="#111111", width=3)
            tx, ty = x0 + 20, y0 + 22
            draw.text((tx, ty), text, fill="#000000", font=font)
            bx1, by1, bx2, by2 = draw.textbbox((tx, ty), text, font=font)
            word_records.append(
                {
                    "id": f"word_{word_id}",
                    "parent": f"line_{r_idx}_{c_idx}",
                    "value": text,
                    "confidence": 96,
                    "x1": bx1,
                    "y1": by1,
                    "x2": bx2,
                    "y2": by2,
                }
            )
            word_id += 1

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), word_records


def _build_borderless_table_png() -> tuple[bytes, list[dict]]:
    """Generate a whitespace-separated 4x4 borderless table PNG with exact word boxes."""
    img = Image.new("RGB", (960, 340), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(22)

    rows = [
        ["Date", "Description", "Department", "Amount"],
        ["2026-01-05", "Cloud Storage", "Engineering", "$120.00"],
        ["2026-01-12", "Team Lunch", "Operations", "$84.50"],
        ["2026-01-19", "Domain Renewal", "Infra", "$18.00"],
    ]
    col_x = [60, 250, 510, 750]
    row_h = 62
    top = 45
    word_records: list[dict] = []
    word_id = 1

    for r_idx, row in enumerate(rows):
        y = top + r_idx * row_h
        for c_idx, text in enumerate(row):
            x = col_x[c_idx]
            draw.text((x, y), text, fill="#111111", font=font)
            bx1, by1, bx2, by2 = draw.textbbox((x, y), text, font=font)
            word_records.append(
                {
                    "id": f"bword_{word_id}",
                    "parent": f"bline_{r_idx}_{c_idx}",
                    "value": text,
                    "confidence": 95,
                    "x1": bx1,
                    "y1": by1,
                    "x2": bx2,
                    "y2": by2,
                }
            )
            word_id += 1

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), word_records


class _StubOCR(OCRInstance):
    def __init__(self, records: list[dict]) -> None:
        self._records = records

    def of(self, document) -> OCRData | None:
        if not self._records:
            return None
        return OCRData(records={0: self._records})


@pytest.fixture(autouse=True)
def _reset_rate_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "_rate_limiter", SlidingWindowRateLimiter(max_requests=20, window_seconds=60))


client = TestClient(main.app)


def test_health_endpoint() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_languages_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OCR_LANG", "eng+hin")
    resp = client.get("/languages")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default"] == "eng+hin"
    assert "eng" in body["supported"]
    assert "hin" in body["supported"]


def test_rejects_wrong_file_type() -> None:
    resp = client.post(
        "/convert",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 415
    assert "detail" in resp.json()

    spoofed = client.post(
        "/convert",
        files={"file": ("fake.png", b"not-an-actual-png", "image/png")},
    )
    assert spoofed.status_code == 415
    assert "detail" in spoofed.json()


def test_rejects_oversized_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1024")
    png_bytes, _ = _build_sample_table_png()
    assert len(png_bytes) > 1024

    resp = client.post(
        "/convert",
        files={"file": ("big.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 413
    assert "detail" in resp.json()


def test_rejects_invalid_lang_parameter() -> None:
    png_bytes, _ = _build_sample_table_png()
    resp = client.post(
        "/convert?lang=eng;ls",
        files={"file": ("table.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 400
    assert "Unsupported OCR language" in resp.json()["detail"]


def test_converts_sample_table_image(monkeypatch: pytest.MonkeyPatch) -> None:
    png_bytes, word_records = _build_sample_table_png()
    created_paths: list[str] = []
    real_writer = converter._write_tables_to_xlsx

    def _spy_writer(tables):
        path = real_writer(tables)
        created_paths.append(path)
        return path

    monkeypatch.setattr(converter, "_write_tables_to_xlsx", _spy_writer)
    if shutil.which("tesseract") is None:
        monkeypatch.setattr(converter, "get_tesseract_ocr", lambda lang: _StubOCR(word_records))

    resp = client.post(
        "/convert",
        files={"file": ("invoice.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    assert (
        resp.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert 'filename="invoice.xlsx"' in resp.headers.get("content-disposition", "")
    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0])

    wb = load_workbook(io.BytesIO(resp.content))
    assert len(wb.sheetnames) >= 1
    sheet = wb[wb.sheetnames[0]]
    values = [[cell.value for cell in row] for row in sheet.iter_rows()]
    assert values[0] == ["Item", "Qty", "Price"]
    assert values[1] == ["Pen", "4", "20"]
    assert values[2] == ["Book", "2", "150"]


def test_borderless_fallback_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    png_bytes, word_records = _build_borderless_table_png()
    if shutil.which("tesseract") is None:
        monkeypatch.setattr(converter, "get_tesseract_ocr", lambda lang: _StubOCR(word_records))

    # Even with borderless=False, backend retries once with borderless_tables=True.
    resp = client.post(
        "/convert?borderless=false",
        files={"file": ("borderless.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    wb = load_workbook(io.BytesIO(resp.content))
    assert len(wb.sheetnames) >= 1
    sheet = wb[wb.sheetnames[0]]
    values = [[cell.value for cell in row] for row in sheet.iter_rows()]
    assert values[0] == ["Date", "Description", "Department", "Amount"]


def test_no_table_found_returns_422(monkeypatch: pytest.MonkeyPatch) -> None:
    blank = Image.new("RGB", (500, 300), "white")
    buf = io.BytesIO()
    blank.save(buf, format="PNG")

    if shutil.which("tesseract") is None:
        monkeypatch.setattr(converter, "get_tesseract_ocr", lambda lang: _StubOCR([]))

    resp = client.post(
        "/convert",
        files={"file": ("blank.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 422
    assert "No table" in resp.json()["detail"]


def test_downscales_oversized_dimensions() -> None:
    huge = Image.new("RGBA", (2600, 1300), (255, 255, 255, 255))
    buf = io.BytesIO()
    huge.save(buf, format="PNG")

    processed_bytes, dims = preprocess_image(buf.getvalue(), max_side=2000)
    assert dims == (2000, 1000)
    with Image.open(io.BytesIO(processed_bytes)) as result:
        assert result.size == (2000, 1000)
        assert result.mode == "RGB"


def test_rate_limit_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "_rate_limiter", SlidingWindowRateLimiter(max_requests=2, window_seconds=60))
    blank = Image.new("RGB", (200, 200), "white")
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    monkeypatch.setattr(converter, "get_tesseract_ocr", lambda lang: _StubOCR([]))

    for _ in range(2):
        r = client.post("/convert", files={"file": ("a.png", buf.getvalue(), "image/png")})
        assert r.status_code == 422

    blocked = client.post("/convert", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
