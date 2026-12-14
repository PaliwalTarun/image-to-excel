"""Pytest suite for the Image to Excel FastAPI backend."""

from __future__ import annotations

import io
import os

import pytest
from fastapi.testclient import TestClient
from img2table.ocr import RapidOCR
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

import converter
import main
from image_utils import preprocess_image
from rate_limiter import SlidingWindowRateLimiter


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf")
        if bold
        else ("arial.ttf", "DejaVuSans.ttf")
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_sample_table_png(width: int = 820, height: int = 320) -> bytes:
    """Generate a clean bordered 3x3 table PNG."""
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

    for r_idx, row in enumerate(rows):
        y0 = top + r_idx * row_h
        y1 = y0 + row_h
        for c_idx, text in enumerate(row):
            x0, x1 = col_x[c_idx], col_x[c_idx + 1]
            draw.rectangle([x0, y0, x1, y1], outline="#111111", width=3)
            draw.text((x0 + 20, y0 + 22), text, fill="#000000", font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_borderless_table_png() -> bytes:
    """Generate a whitespace-separated 4x4 borderless table PNG."""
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

    for r_idx, row in enumerate(rows):
        y = top + r_idx * row_h
        for c_idx, text in enumerate(row):
            draw.text((col_x[c_idx], y), text, fill="#111111", font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_small_single_char_table_png() -> bytes:
    """Reproduce a small (313x240) table with merged headers and single-letter cells A-D."""
    img = Image.new("RGB", (313, 240), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(13)
    font_bold = _load_font(13, bold=True)

    cols = [6, 76, 172, 268, 307]
    rows_y = [6, 36, 66, 98, 130, 162, 194, 232]

    # Header shaded background
    draw.rectangle([cols[0], rows_y[0], cols[-1], rows_y[2]], fill="#F2F2F2")

    # Outer and horizontal grid lines
    for y in rows_y:
        if y == rows_y[1]:
            draw.line([cols[1], y, cols[3], y], fill="#C8C8C8", width=1)
        else:
            draw.line([cols[0], y, cols[-1], y], fill="#C8C8C8", width=1)

    # Vertical grid lines (respecting merged header spans)
    draw.line([cols[0], rows_y[0], cols[0], rows_y[-1]], fill="#C8C8C8", width=1)
    draw.line([cols[1], rows_y[0], cols[1], rows_y[-1]], fill="#C8C8C8", width=1)
    draw.line([cols[2], rows_y[1], cols[2], rows_y[-1]], fill="#C8C8C8", width=1)
    draw.line([cols[3], rows_y[0], cols[3], rows_y[-1]], fill="#C8C8C8", width=1)
    draw.line([cols[4], rows_y[0], cols[4], rows_y[-1]], fill="#C8C8C8", width=1)

    draw.text((14, 28), "Sections", fill="#000000", font=font_bold)
    draw.text((112, 14), "Number of Students", fill="#000000", font=font_bold)
    draw.text((82, 43), "Morning Shift", fill="#000000", font=font_bold)
    draw.text((184, 43), "Night Shift", fill="#000000", font=font_bold)
    draw.text((272, 28), "Total", fill="#000000", font=font_bold)

    body = [
        ["A", "12", "28", "40"],
        ["B", "17", "8", "25"],
        ["C", "25", "12", "37"],
        ["D", "28", "20", "48"],
        ["Total", "82", "68", "150"],
    ]
    for r_idx, row_vals in enumerate(body):
        y = rows_y[r_idx + 2] + 9
        f = font_bold if r_idx == 4 else font
        for c_idx, val in enumerate(row_vals):
            cx = (cols[c_idx] + cols[c_idx + 1]) // 2 - len(val) * 3
            draw.text((cx, y), val, fill="#000000", font=f)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_pdf_from_images(images: list[Image.Image]) -> bytes:
    """Save one or more Pillow images as a multi-page PDF."""
    buf = io.BytesIO()
    first, rest = images[0], images[1:]
    first.save(buf, format="PDF", resolution=150.0, save_all=bool(rest), append_images=rest)
    return buf.getvalue()


def _build_digital_table_pdf() -> bytes:
    """Create a 1-page digital PDF containing vector table borders and embedded text."""
    # Draw a 2x2 table in PDF user units (612x792 pt):
    # cols: x=60, 260, 460; rows: y=660..700 (row 0), y=620..660 (row 1)
    stream = "\n".join(
        [
            "q 1.5 w 0 0 0 RG",
            "60 620 400 80 re S",
            "260 620 m 260 700 l S",
            "60 660 m 460 660 l S",
            "Q",
            "BT /F1 14 Tf 1 0 0 1 80 675 Tm (Name) Tj ET",
            "BT /F1 14 Tf 1 0 0 1 280 675 Tm (Score) Tj ET",
            "BT /F1 14 Tf 1 0 0 1 80 635 Tm (Alice) Tj ET",
            "BT /F1 14 Tf 1 0 0 1 280 635 Tm (95) Tj ET",
        ]
    ).encode("ascii")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


@pytest.fixture(autouse=True)
def _reset_rate_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main,
        "_rate_limiter",
        SlidingWindowRateLimiter(max_requests=20, window_seconds=60),
    )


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


def test_selects_rapidocr_or_tesseract_by_language(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_tess = object()
    called_langs: list[str] = []

    def _fake_tess(lang: str):
        called_langs.append(lang)
        return sentinel_tess

    monkeypatch.setattr(converter, "get_tesseract_ocr", _fake_tess)

    assert isinstance(converter.select_ocr_engine("eng"), RapidOCR)
    assert isinstance(converter.select_ocr_engine("spa+eng"), RapidOCR)
    assert isinstance(converter.select_ocr_engine("chi_sim"), RapidOCR)

    assert converter.select_ocr_engine("eng+hin") is sentinel_tess
    assert converter.select_ocr_engine("ara") is sentinel_tess
    assert called_langs == ["eng+hin", "ara"]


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
    png_bytes = _build_sample_table_png()
    assert len(png_bytes) > 1024

    resp = client.post(
        "/convert",
        files={"file": ("big.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 413
    assert "detail" in resp.json()


def test_rejects_invalid_lang_parameter() -> None:
    png_bytes = _build_sample_table_png()
    resp = client.post(
        "/convert?lang=eng;ls",
        files={"file": ("table.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 400
    assert "Unsupported OCR language" in resp.json()["detail"]


def test_converts_sample_table_image(monkeypatch: pytest.MonkeyPatch) -> None:
    png_bytes = _build_sample_table_png()
    created_paths: list[str] = []
    real_writer = converter._write_tables_to_xlsx

    def _spy_writer(tables):
        path = real_writer(tables)
        created_paths.append(path)
        return path

    monkeypatch.setattr(converter, "_write_tables_to_xlsx", _spy_writer)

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


def test_converts_small_table_with_single_char_cells() -> None:
    png_bytes = _build_small_single_char_table_png()

    resp = client.post(
        "/convert",
        files={"file": ("students.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200

    wb = load_workbook(io.BytesIO(resp.content))
    sheet = wb[wb.sheetnames[0]]
    values = [[cell.value for cell in row] for row in sheet.iter_rows()]
    assert values[2] == ["A", "12", "28", "40"]
    assert values[3] == ["B", "17", "8", "25"]
    assert values[4] == ["C", "25", "12", "37"]
    assert values[5] == ["D", "28", "20", "48"]
    assert values[6] == ["Total", "82", "68", "150"]


def test_borderless_fallback_succeeds() -> None:
    png_bytes = _build_borderless_table_png()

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
    assert values[1] == ["2026-01-05", "Cloud Storage", "Engineering", "$120.00"]


def test_no_table_found_returns_422() -> None:
    blank = Image.new("RGB", (500, 300), "white")
    buf = io.BytesIO()
    blank.save(buf, format="PNG")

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

    processed_bytes, dims = preprocess_image(buf.getvalue(), max_side=2000, border_pad=24)
    assert max(dims) <= 2000
    assert dims == (2000, 1024)
    with Image.open(io.BytesIO(processed_bytes)) as result:
        assert result.size == (2000, 1024)
        assert result.mode == "RGB"


def test_upscales_small_image_and_adds_padding() -> None:
    tiny = Image.new("RGBA", (313, 240), (255, 255, 255, 255))
    buf = io.BytesIO()
    tiny.save(buf, format="PNG")

    processed_bytes, dims = preprocess_image(buf.getvalue(), max_side=2000, min_side=1200, border_pad=24)
    assert dims == (987, 768)
    with Image.open(io.BytesIO(processed_bytes)) as result:
        assert result.size == (987, 768)
        assert result.mode == "RGB"


def test_rate_limit_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main,
        "_rate_limiter",
        SlidingWindowRateLimiter(max_requests=2, window_seconds=60),
    )
    blank = Image.new("RGB", (200, 200), "white")
    buf = io.BytesIO()
    blank.save(buf, format="PNG")

    for _ in range(2):
        r = client.post("/convert", files={"file": ("a.png", buf.getvalue(), "image/png")})
        assert r.status_code == 422

    blocked = client.post("/convert", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def test_converts_scanned_pdf_table() -> None:
    img_bytes = _build_sample_table_png()
    with Image.open(io.BytesIO(img_bytes)) as img:
        pdf_bytes = _build_pdf_from_images([img.convert("RGB")])

    resp = client.post(
        "/convert",
        files={"file": ("scanned_report.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert 'filename="scanned_report.xlsx"' in resp.headers.get("content-disposition", "")

    wb = load_workbook(io.BytesIO(resp.content))
    assert wb.sheetnames == ["Page 1 - Table 1"]
    sheet = wb["Page 1 - Table 1"]
    values = [[cell.value for cell in row] for row in sheet.iter_rows()]
    assert values[0] == ["Item", "Qty", "Price"]
    assert values[1] == ["Pen", "4", "20"]
    assert values[2] == ["Book", "2", "150"]


def test_converts_digital_pdf_table() -> None:
    pdf_bytes = _build_digital_table_pdf()
    resp = client.post(
        "/convert",
        files={"file": ("digital.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    wb = load_workbook(io.BytesIO(resp.content))
    assert wb.sheetnames == ["Page 1 - Table 1"]
    sheet = wb["Page 1 - Table 1"]
    values = [[cell.value for cell in row] for row in sheet.iter_rows()]
    assert values[0] == ["Name", "Score"]
    assert values[1] == ["Alice", "95"]


def test_rejects_corrupt_pdf() -> None:
    resp = client.post(
        "/convert",
        files={"file": ("broken.pdf", b"%PDF-1.4\nnot valid pdf data", "application/pdf")},
    )
    assert resp.status_code == 415
    assert "PDF" in resp.json()["detail"]


def test_rejects_pdf_exceeding_max_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_PDF_PAGES", "1")
    img_bytes = _build_sample_table_png()
    with Image.open(io.BytesIO(img_bytes)) as img:
        rgb = img.convert("RGB")
        pdf_bytes = _build_pdf_from_images([rgb, rgb])

    resp = client.post(
        "/convert",
        files={"file": ("two_pages.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 413
    assert "pages" in resp.json()["detail"].lower()


def test_blank_pdf_returns_422() -> None:
    blank = Image.new("RGB", (600, 400), "white")
    pdf_bytes = _build_pdf_from_images([blank])

    resp = client.post(
        "/convert",
        files={"file": ("blank.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 422
    assert "No table" in resp.json()["detail"]
