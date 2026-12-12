"""Table detection, hybrid OCR extraction (RapidOCR + Tesseract), and XLSX export."""

from __future__ import annotations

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


def _write_tables_to_xlsx(tables: list[ExtractedTable]) -> str:
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        out_path = tmp.name

    try:
        workbook = xlsxwriter.Workbook(out_path, {"in_memory": True})
        cell_format = workbook.add_format(
            {"align": "center", "valign": "vcenter", "text_wrap": True}
        )
        cell_format.set_border()

        for idx, table in enumerate(tables):
            sheet = workbook.add_worksheet(name=f"Table {idx + 1}")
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
