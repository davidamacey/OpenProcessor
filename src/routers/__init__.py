"""
FastAPI routers for the unified YOLO inference API.

Routers:
- health: Health checks and monitoring
- models: Model upload, export, and management
- detect: YOLO object detection
- embed: image, text, batch and box embeddings of the core encoder (OP_CORE_ENCODER)
- faces: Face detection and recognition (SCRFD + ArcFace)
- persons: Person management (face clustering, naming, merging)
- ingest: Data ingestion with duplicate detection and multi-index routing
- search: Visual similarity search (image, text, face, OCR)
- analyze: Combined analysis (YOLO + faces + CLIP + OCR)
- clusters: FAISS IVF clustering and albums
- query: Data retrieval and statistics
- ocr: PP-OCRv6 text extraction
- v1: Versioned API (all endpoints under /v1)
"""

from src.routers.analyze import router as analyze_router
from src.routers.clusters import router as clusters_router
from src.routers.detect import router as detect_router
from src.routers.embed import router as embed_router
from src.routers.faces import router as faces_router
from src.routers.health import router as health_router
from src.routers.ingest import router as ingest_router
from src.routers.models import router as models_router
from src.routers.ocr import router as ocr_router
from src.routers.persons import router as persons_router
from src.routers.query import router as query_router
from src.routers.search import router as search_router
from src.routers.v1 import router as v1_router


__all__ = [
    'analyze_router',
    'clusters_router',
    'detect_router',
    'embed_router',
    'faces_router',
    'health_router',
    'ingest_router',
    'models_router',
    'ocr_router',
    'persons_router',
    'query_router',
    'search_router',
    'v1_router',
]
