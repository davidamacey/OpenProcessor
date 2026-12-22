"""
Unified Visual AI API Service.

A high-performance FastAPI service providing comprehensive visual AI capabilities:
- Object detection (YOLO11)
- Face detection and recognition (SCRFD + ArcFace)
- Image and text embeddings (MobileCLIP)
- Visual similarity search (PostgreSQL vectors)
- Data ingestion with duplicate detection
- OCR text extraction (PP-OCRv6)
- Clustering and album organization (FAISS IVF)

All inference runs on the GPU frame engine, which decodes each photo once and calls the served models.

The application is assembled in ``src.app.factory``; this module only builds the
instance that ``uvicorn src.main:app`` serves.
"""

from src.app.factory import create_app
from src.config import get_settings
from src.core.logging import configure_logging


settings = get_settings()
configure_logging(json_logs=settings.json_logs, log_level=settings.log_level)

app = create_app()
