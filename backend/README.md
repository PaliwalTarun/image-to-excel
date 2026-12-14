# Image & PDF to Excel Backend (`/backend`)

FastAPI service that extracts tables from uploaded images (`JPG`, `JPEG`, `PNG`, `WebP`) and **PDFs** (both digital and scanned, up to `MAX_PDF_PAGES` pages) using [`img2table`](https://github.com/xavctn/img2table) + **RapidOCR (PP-OCRv6 ONNX)**, **Tesseract OCR**, and **PdfOCR** and returns an `.xlsx` download.

## OCR Engine Strategy (512 MB RAM Optimized)
- **Digital PDFs:** Uses `PdfOCR` (`pypdfium2` embedded text extraction, 0 OCR overhead) page-by-page.
- **Scanned PDFs & Images (`eng`, `spa`, `fra`, `deu`, `por`, `chi_sim`, `jpn`):** Uses **RapidOCR (`PP-OCRv6` ONNX)** (~162 MB RSS, handles small screenshots, single-character cells, and merged headers accurately).
- **Non-Latin/CJK Scripts (`hin`, `ara`, `rus`, `kor`):** Uses **Lossless Tesseract OCR** (`n_threads=1`, PNG hOCR input, 0 MB idle RAM).

## Features
- `GET /` — lightweight health/wake-up endpoint (`{"status": "ok"}`).
- `GET /languages` — returns the default `OCR_LANG` and supported OCR language codes.
- `POST /convert` — accepts multipart field `file` (`JPG/JPEG/PNG/WebP/PDF`) plus optional query parameters:
  - `borderless` (`bool`, default `false`): enable borderless table detection directly. (If `false` and no table is found, automatically retries once with `borderless_tables=True` before returning `422`.)
  - `lang` (`str`, optional): override OCR language for the request (e.g. `eng`, `eng+hin`, `spa`, `chi_sim`), strictly validated against installed packs.
- Enforces max upload size (`8 MB` -> `413`), max PDF page count (`10` -> `413`), format/header verification (`JPG/PNG/WebP/PDF` -> `415`), `>2000 px` long-side Pillow downscaling + EXIF auto-orientation, in-memory per-IP rate limiting (`20 req/min` -> `429`), and `BackgroundTask` temp-file deletion.

## Local Testing with Docker

Build and run from inside `backend/`:

```bash
cd backend
docker build -t img2excel-backend .
docker run --rm -p 10000:10000 -e OCR_LANG=eng img2excel-backend
```

Test with `curl`:

```bash
# 1. Health / wake check
curl http://localhost:10000/

# 2. Supported OCR languages
curl http://localhost:10000/languages

# 3. Convert a bordered table image to Excel
curl -X POST "http://localhost:10000/convert" \
  -F "file=@../poc/samples/sample_bordered.png" \
  --output output.xlsx

# 4. Convert a borderless or multi-language table (e.g. English + Hindi)
curl -X POST "http://localhost:10000/convert?borderless=true&lang=eng+hin" \
  -F "file=@../poc/samples/sample_borderless.png" \
  --output output_borderless.xlsx

# 5. Convert a digital or scanned PDF to Excel
curl -X POST "http://localhost:10000/convert" \
  -F "file=@sample_report.pdf" \
  --output report.xlsx
```

Open interactive API docs at: `http://localhost:10000/docs`

## Local Unit Tests (without Docker)

```powershell
cd backend
..\poc\.venv\Scripts\pip.exe install -r requirements-dev.txt
..\poc\.venv\Scripts\python.exe -m pytest -v
```

## Environment Variables
| Variable | Default | Description |
|---|---|---|
| `PORT` | `10000` | Port bound by Uvicorn (injected automatically by Render). |
| `OCR_LANG` | `eng` | Default language(s), e.g. `eng+hin`. |
| `OCR_ENGINE` | `auto` | `auto` (RapidOCR for Latin/CJK, Tesseract for hin/ara/rus/kor), `rapidocr`, or `tesseract`. |
| `RATE_LIMIT_PER_MIN` | `20` | Max `/convert` requests per minute per client IP. |
| `MAX_IMAGE_SIDE` | `2000` | Max pixel dimension on longest side after resizing/padding. |
| `MIN_IMAGE_SIDE` | `1200` | Images smaller than this on the long side are upscaled (up to 3x) for better OCR. |
| `TARGET_UPSCALE_SIDE` | `1600` | Target long-side pixels when upscaling small screenshots/crops. |
| `OCR_MIN_CONFIDENCE` | `15` | Minimum confidence (0-99); low threshold keeps short single-char cells. |
| `MAX_UPLOAD_BYTES` | `8388608` | Max upload size in bytes (8 MB). |
| `MAX_PDF_PAGES` | `10` | Max number of pages allowed per uploaded PDF (protects 512 MB RAM). |
| `MAX_CONCURRENT_JOBS` | `1` | Max simultaneous conversion jobs (protects 512 MB RAM). |

## Supported OCR Languages Pre-installed in Docker
`eng` (English), `hin` (Hindi), `spa` (Spanish), `fra` (French), `deu` (German), `por` (Portuguese), `ara` (Arabic), `rus` (Russian), `chi_sim` (Chinese Simplified), `jpn` (Japanese), `kor` (Korean).
