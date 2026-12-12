"""Evaluate img2table table detection and Excel export on sample images."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from img2table.document import Image as Img2TableImage
from img2table.ocr import TesseractOCR
from openpyxl import load_workbook


def _init_ocr(lang: str) -> TesseractOCR | None:
    try:
        return TesseractOCR(n_threads=1, lang=lang)
    except OSError as exc:
        print(f"[WARN] Tesseract OCR unavailable ({exc}). Running geometry-only detection (ocr=None).")
        return None


def evaluate_image(image_path: Path, output_dir: Path, ocr: TesseractOCR | None) -> None:
    raw_bytes = image_path.read_bytes()

    for detect_rotation in (False, True):
        for borderless in (False, True):
            t0 = time.perf_counter()
            doc = Img2TableImage(src=raw_bytes, detect_rotation=detect_rotation)
            tables = doc.extract_tables(
                ocr=ocr,
                implicit_rows=True,
                borderless_tables=borderless,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000

            shapes = [
                (len(t.content), len(next(iter(t.content.values()), [])))
                for t in tables
            ]
            print(
                f"{image_path.name:28s} | rotate={str(detect_rotation):5s} | "
                f"borderless={str(borderless):5s} | tables={len(tables)} | "
                f"shapes={shapes} | {elapsed_ms:6.1f} ms"
            )

            if tables and detect_rotation and borderless:
                out_xlsx = output_dir / f"{image_path.stem}.xlsx"
                doc.to_xlsx(
                    dest=out_xlsx,
                    ocr=ocr,
                    implicit_rows=True,
                    borderless_tables=borderless,
                )
                wb = load_workbook(out_xlsx)
                print(f"   -> Exported {out_xlsx.name} (sheets: {wb.sheetnames})")
                if ocr is not None:
                    first_sheet = wb[wb.sheetnames[0]]
                    preview_rows = [
                        [cell.value for cell in row]
                        for row in list(first_sheet.iter_rows())[:3]
                    ]
                    print(f"   -> Sample rows: {preview_rows}")

    # Also verify what happens on a blank/no-table image with to_xlsx
    blank_buf = io.BytesIO()
    from PIL import Image as PilImage

    PilImage.new("RGB", (400, 200), "white").save(blank_buf, format="PNG")
    blank_doc = Img2TableImage(src=blank_buf.getvalue())
    blank_tables = blank_doc.extract_tables(ocr=ocr, implicit_rows=True, borderless_tables=True)
    if image_path.name == "sample_bordered.png":
        print(f"[Check] Blank image extract_tables count = {len(blank_tables)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate img2table on sample images.")
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "samples",
        help="Directory containing sample PNG/JPG images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Directory to write exported .xlsx files.",
    )
    parser.add_argument("--lang", default="eng", help="Tesseract OCR language (default: eng).")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ocr = _init_ocr(args.lang)

    image_paths = sorted(
        p for p in args.samples_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.samples_dir}. Run generate_samples.py first.")

    print("-" * 96)
    for img_path in image_paths:
        evaluate_image(img_path, args.output_dir, ocr)
        print("-" * 96)


if __name__ == "__main__":
    main()
