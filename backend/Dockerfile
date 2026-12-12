FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Tesseract OCR (for Hindi/Arabic/Russian/Korean), curated language packs,
# and OpenCV + ONNX Runtime system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-hin \
        tesseract-ocr-spa \
        tesseract-ocr-fra \
        tesseract-ocr-deu \
        tesseract-ocr-por \
        tesseract-ocr-ara \
        tesseract-ocr-rus \
        tesseract-ocr-chi-sim \
        tesseract-ocr-jpn \
        tesseract-ocr-kor \
        libgl1 \
        libglib2.0-0 \
        libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# Re-enforce opencv-contrib-python after rapidocr installs opencv-python-headless
# so cv2.ximgproc (required by img2table) remains available.
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --force-reinstall --no-deps opencv-contrib-python && \
    python -c "import cv2; assert hasattr(cv2.ximgproc, 'niBlackThreshold'); from img2table.ocr import RapidOCR"

COPY . .

# Render injects PORT; keep 1 worker to fit cleanly within 512 MB RAM
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
