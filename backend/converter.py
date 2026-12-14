"""Table detection, hybrid OCR extraction (RapidOCR + Tesseract), and XLSX export."""

from __future__ import annotations

import gc
import logging
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import xlsxwriter
from fastapi import HTTPException
from img2table.document import PDF as Img2TablePDF
from img2table.document import Image as Img2TableImage
from img2table.ocr import RapidOCR, TesseractOCR
from img2table.ocr._types import OCRInstance
from img2table.tables.extraction import ExtractedTable

from config import RAPIDOCR_BUNDLED_LANGS, SUPPORTED_OCR_LANGS

logger = logging.getLogger("img2excel.converter")

_LANG_TOKEN_RE = re.compile(r"^[a-z]{3}(?:_[a-z]+)?$")
_MAX_COMBINED_LANGS = 3


class LosslessTesseractOCR(TesseractOCR):
    """TesseractOCR subclass that writes lossless PNGs instead of JPEGs before hOCR."""

    def hocr(self, image: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_f:
            tmp_file = tmp_f.name

        try:
            # img2table passes RGB arrays; convert to BGR for OpenCV PNG encoding.
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(tmp_file, bgr)
            hocr_bytes = subprocess.check_output(
                [
                    "tesseract",
                    tmp_file,
                    "stdout",
                    "--psm",
                    str(self.psm),
                    "-l",
                    self.lang,
                    "hocr",
                ],
                env=self.env,
                stderr=subprocess.STDOUT,
            )
            return hocr_bytes.decode("utf-8")
        finally:
            Path(tmp_file).unlink(missing_ok=True)


def validate_ocr_lang(raw_lang: str) -> str:
    """
    Validate a '+'-joined language specification against the curated allowlist.
    """
    cleaned = raw_lang.strip().lower()
    if not cleaned:
        raise HTTPException(status_code=400, detail="OCR language parameter cannot be empty.")

    tokens = [part.strip() for part in cleaned.split("+") if part.strip()]
    if not tokens:
        raise HTTPException(status_code=400, detail="OCR language parameter cannot be empty.")

    deduped = list(dict.fromkeys(tokens))
    if len(deduped) > _MAX_COMBINED_LANGS:
        raise HTTPException(
            status_code=400,
            detail=f"At most {_MAX_COMBINED_LANGS} OCR languages can be combined per request.",
        )

    for token in deduped:
        if not _LANG_TOKEN_RE.fullmatch(token) or token not in SUPPORTED_OCR_LANGS:
            supported_list = ", ".join(sorted(SUPPORTED_OCR_LANGS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported OCR language '{token}'. Supported codes: {supported_list}.",
            )

    return "+".join(deduped)


@lru_cache(maxsize=1)
def get_rapid_ocr() -> OCRInstance:
    """
    Lazily create a single memory-bounded RapidOCR instance (PP-OCRv6 ONNX).
    Bundled models cover English, Latin European scripts, Chinese Simplified, and Japanese.
    """
    from rapidocr import LangRec

    return RapidOCR(
        params={
            "Global.log_level": "warning",
            "Rec.lang_type": LangRec.EN,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
        }
    )


@lru_cache(maxsize=8)
def get_tesseract_ocr(lang: str) -> OCRInstance:
    """Lazily create a single-threaded LosslessTesseractOCR instance per language."""
    return LosslessTesseractOCR(n_threads=1, lang=lang)


def select_ocr_engine(lang: str, engine_pref: str = "auto") -> OCRInstance:
    """
    Choose the optimal OCR backend for the requested language while staying within 512 MB RAM.
    - 'auto' (default): RapidOCR for English/Latin/Chinese/Japanese; Tesseract for Hindi/Arabic/Russian/Korean.
    - 'rapidocr': Force RapidOCR.
    - 'tesseract': Force LosslessTesseractOCR.
    """
    tokens = set(lang.split("+"))
    if engine_pref == "rapidocr":
        return get_rapid_ocr()
    if engine_pref == "tesseract":
        return get_tesseract_ocr(lang)
    if tokens.issubset(RAPIDOCR_BUNDLED_LANGS):
        return get_rapid_ocr()
    return get_tesseract_ocr(lang)


def _has_usable_tables(tables: list[ExtractedTable]) -> bool:
    if not tables:
        return False
    return any(
        cell.value is not None and str(cell.value).strip() != ""
        for table in tables
        for row in table.content.values()
        for cell in row
    )


def _write_tables_to_xlsx(
    tables: list[ExtractedTable],
    sheet_names: list[str] | None = None,
) -> str:
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        out_path = tmp.name

    try:
        workbook = xlsxwriter.Workbook(out_path, {"in_memory": True})
        cell_format = workbook.add_format(
            {"align": "center", "valign": "vcenter", "text_wrap": True}
        )
        cell_format.set_border()

        for idx, table in enumerate(tables):
            raw_name = sheet_names[idx] if sheet_names and idx < len(sheet_names) else f"Table {idx + 1}"
            sheet = workbook.add_worksheet(name=raw_name[:31])
            table._to_worksheet(sheet=sheet, cell_fmt=cell_format)

        workbook.close()

        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("Generated Excel file was empty.")
        return out_path
    except Exception:
        remove_file_quietly(out_path)
        raise


def remove_file_quietly(path: str) -> None:
    """Best-effort temporary file deletion."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        logger.warning("Failed to remove temporary output file")


def convert_image_bytes_to_xlsx(
    image_bytes: bytes,
    borderless: bool,
    lang: str,
    min_confidence: int = 15,
    engine_pref: str = "auto",
    ocr_factory: Callable[[str, str], OCRInstance] | None = None,
) -> tuple[str, int, bool]:
    """
    Detect tables in image bytes and write them to a temporary .xlsx file.

    Returns (xlsx_path, table_count, used_borderless).
    """
    factory = ocr_factory or select_ocr_engine
    try:
        ocr = factory(lang, engine_pref)
    except OSError as exc:
        logger.exception("OCR engine initialization failed for lang=%s", lang)
        raise HTTPException(
            status_code=503,
            detail="OCR engine is temporarily unavailable for the requested language.",
        ) from exc

    doc = Img2TableImage(src=image_bytes, detect_rotation=True)
    used_borderless = borderless

    try:
        tables = doc.extract_tables(
            ocr=ocr,
            implicit_rows=True,
            borderless_tables=borderless,
            min_confidence=min_confidence,
        )

        if not _has_usable_tables(tables) and not borderless:
            logger.info("No bordered table found; retrying with borderless_tables=True")
            used_borderless = True
            tables = doc.extract_tables(
                ocr=ocr,
                implicit_rows=True,
                borderless_tables=True,
                min_confidence=min_confidence,
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Table extraction failed unexpectedly")
        raise HTTPException(
            status_code=422,
            detail="No table could be read from this image. Try a clearer, straight-on photo.",
        ) from exc

    if not _has_usable_tables(tables):
        raise HTTPException(
            status_code=422,
            detail=(
                "No table found in this image. Try enabling borderless mode "
                "or taking a clearer, straight-on photo."
            ),
        )

    out_path = _write_tables_to_xlsx(tables)
    return out_path, len(tables), used_borderless


def _extract_pdf_page_tables(
    pdf_bytes: bytes,
    page_idx: int,
    has_digital_text: bool,
    ocr: OCRInstance,
    borderless: bool,
    min_confidence: int,
) -> tuple[list[ExtractedTable], bool]:
    """Extract tables from a single PDF page, falling back from digital text to OCR/borderless."""
    used_borderless = borderless
    pdf_doc = Img2TablePDF(
        src=pdf_bytes,
        pages=[page_idx],
        detect_rotation=not has_digital_text,
        pdf_text_extraction=has_digital_text,
    )
    page_tables = pdf_doc.extract_tables(
        ocr=ocr,
        implicit_rows=True,
        borderless_tables=borderless,
        min_confidence=min_confidence,
    ).get(page_idx, [])

    if not _has_usable_tables(page_tables) and not borderless:
        used_borderless = True
        page_tables = pdf_doc.extract_tables(
            ocr=ocr,
            implicit_rows=True,
            borderless_tables=True,
            min_confidence=min_confidence,
        ).get(page_idx, [])

    # Handle hybrid PDFs where a scanned table image sits alongside minor header/footer text.
    if not _has_usable_tables(page_tables) and has_digital_text:
        ocr_doc = Img2TablePDF(
            src=pdf_bytes,
            pages=[page_idx],
            detect_rotation=True,
            pdf_text_extraction=False,
        )
        page_tables = ocr_doc.extract_tables(
            ocr=ocr,
            implicit_rows=True,
            borderless_tables=True,
            min_confidence=min_confidence,
        ).get(page_idx, [])
        if _has_usable_tables(page_tables):
            used_borderless = True

    return page_tables, used_borderless


def convert_pdf_bytes_to_xlsx(
    pdf_bytes: bytes,
    page_has_text: list[bool],
    borderless: bool,
    lang: str,
    min_confidence: int = 15,
    engine_pref: str = "auto",
    ocr_factory: Callable[[str, str], OCRInstance] | None = None,
) -> tuple[str, int, bool]:
    """
    Detect tables across PDF pages one page at a time (to keep RAM low)
    and write all extracted tables into a single .xlsx workbook.

    Returns (xlsx_path, table_count, used_borderless).
    """
    factory = ocr_factory or select_ocr_engine
    try:
        ocr = factory(lang, engine_pref)
    except OSError as exc:
        logger.exception("OCR engine initialization failed for lang=%s", lang)
        raise HTTPException(
            status_code=503,
            detail="OCR engine is temporarily unavailable for the requested language.",
        ) from exc

    all_tables: list[ExtractedTable] = []
    sheet_names: list[str] = []
    used_borderless = borderless

    try:
        for page_idx, has_text in enumerate(page_has_text):
            page_tables, page_borderless = _extract_pdf_page_tables(
                pdf_bytes=pdf_bytes,
                page_idx=page_idx,
                has_digital_text=has_text,
                ocr=ocr,
                borderless=borderless,
                min_confidence=min_confidence,
            )
            used_borderless = used_borderless or page_borderless
            if _has_usable_tables(page_tables):
                for t_idx, table in enumerate(page_tables):
                    all_tables.append(table)
                    sheet_names.append(f"Page {page_idx + 1} - Table {t_idx + 1}")
            gc.collect()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("PDF table extraction failed unexpectedly")
        raise HTTPException(
            status_code=422,
            detail="No table could be read from this PDF.",
        ) from exc

    if not _has_usable_tables(all_tables):
        raise HTTPException(
            status_code=422,
            detail="No table found in this PDF. Try enabling borderless mode if lines are missing.",
        )

    out_path = _write_tables_to_xlsx(all_tables, sheet_names=sheet_names)
    return out_path, len(all_tables), used_borderless
