# Phase 0: `img2table` Evaluation (`/poc`)

This proof-of-concept evaluates [`img2table`](https://github.com/xavctn/img2table) for table detection and `.xlsx` export before building the full backend and Android app.

## Setup

```powershell
cd poc
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** Full OCR text extraction requires the **Tesseract OCR** binary (`tesseract` on `PATH`). If `tesseract` is not installed locally, `evaluate.py` automatically falls back to `ocr=None` so you can still verify table grid/cell structure detection (`rows x cols`) and `.xlsx` export.

## Generate Sample Images & Run Evaluation

```powershell
python generate_samples.py
python evaluate.py
```

- Sample images are written to `poc/samples/`:
  - `sample_bordered.png` — clean bordered 5x5 table
  - `sample_borderless.png` — whitespace-aligned 5x4 table with no gridlines
  - `sample_tilted_noisy.png` — rotated (1.8°) and slightly blurred table
- Exported spreadsheets are written to `poc/output/*.xlsx`.
- You can also drop any real receipt, report, or screenshot into `poc/samples/` and re-run `python evaluate.py`.
