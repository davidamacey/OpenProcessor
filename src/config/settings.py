"""
Centralized configuration using Pydantic Settings.

All configuration is loaded from environment variables with sensible defaults.
Use get_settings() to access the singleton settings instance.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config.crop_encoder import CROP_ENCODERS, DEFAULT_CROP_SIZE
from src.config.env import env_choice, env_str


def _read_version() -> str:
    """Read version from VERSION file at project root."""
    version_file = Path(__file__).resolve().parent.parent.parent / 'VERSION'
    try:
        return version_file.read_text().strip()
    except FileNotFoundError:
        return '0.0.0'


class TritonModelConfig:
    """Model configurations for visual search pipeline."""

    # Object Detection — default detector for endpoints that don't pass an
    # explicit model_name. Override via YOLO_MODEL env to switch families
    # (e.g. YOLO_MODEL=yolo26_small_trt); the output-format adapter is
    # resolved per model from Triton metadata; every family serves the fused
    # [300, 6] tensor, so any exported engine works interchangeably.
    YOLO_MODEL = env_str('YOLO_MODEL', 'yolov11_small_trt_end2end')

    # Face Detection/Recognition (SCRFD + Umeyama alignment + ArcFace)
    FACE_DETECT_MODEL = env_str('FACE_DETECT_MODEL', 'scrfd_10g_bnkps')
    ARCFACE_MODEL = env_str('ARCFACE_MODEL', 'arcface_w600k_r50')

    # The encoder family of the core routes (/embed, /analyze, /search, core /ingest, core
    # duplicates): 'pe' (default) or 'mobileclip'. Rows: src/services/core_encoder.py. Curation and
    # the gallery are PE only. A change needs a re-ingest of the core indexes (env.template).
    CORE_ENCODER: Literal['pe', 'mobileclip'] = env_choice(
        'OP_CORE_ENCODER', ('pe', 'mobileclip'), 'pe'
    )

    # CLIP Embeddings
    CLIP_IMAGE_MODEL = env_str('CLIP_IMAGE_MODEL', 'mobileclip2_s2_image_encoder')
    CLIP_TEXT_MODEL = env_str('CLIP_TEXT_MODEL', 'mobileclip2_s2_text_encoder')

    # OCR
    OCR_DET_MODEL = env_str('OCR_DET_MODEL', 'paddleocr_det_trt')
    OCR_REC_MODEL = env_str('OCR_REC_MODEL', 'paddleocr_rec_trt')
    OCR_PIPELINE_MODEL = env_str('OCR_PIPELINE_MODEL', 'ocr_pipeline')

    # PE-Core (semantic search / curation embeddings). The frame encoder and the crop encoder are
    # two models: the crop one has its own input size (a square per box, letterboxed) and its own
    # vector space. PE_CROP_SIZE is the size the crop engine was built at (export/README.md): 224 or
    # 336, each its own space (src/config/crop_encoder.py); anything else refuses start-up.
    PE_IMAGE_MODEL = env_str('PE_IMAGE_MODEL', 'pe_image_encoder')
    PE_CROP_MODEL = env_str('PE_CROP_MODEL', 'pe_crop_encoder')
    PE_CROP_SIZE = int(
        env_choice('PE_CROP_SIZE', tuple(str(s) for s in CROP_ENCODERS), str(DEFAULT_CROP_SIZE))
    )
    PE_TEXT_MODEL = env_str('PE_TEXT_MODEL', 'pe_text_encoder')


class Settings(BaseSettings):
    """
    Application settings with environment variable support.

    All settings can be overridden via environment variables.
    Example: TRITON_URL=localhost:8001 python -m src.main
    """

    # ==========================================================================
    # Triton Configuration
    # ==========================================================================
    triton_url: str = Field(
        default='triton-server:8001', description='Triton Inference Server gRPC endpoint'
    )

    triton_grpc_timeout: float = Field(default=30.0, description='gRPC timeout in seconds')

    # ==========================================================================
    # OpenSearch Configuration
    # ==========================================================================
    opensearch_url: str = Field(
        default='http://opensearch:9200', description='OpenSearch endpoint URL'
    )

    opensearch_index: str = Field(
        default='visual_search', description='OpenSearch index name for visual search'
    )

    opensearch_timeout: int = Field(default=30, description='OpenSearch timeout in seconds')

    # ==========================================================================
    # Performance Configuration
    # ==========================================================================
    max_file_size_mb: int = Field(default=50, description='Maximum upload file size in MB')

    slow_request_threshold_ms: int = Field(
        default=100, description='Log requests slower than this threshold'
    )

    # Image preprocessing defaults
    default_max_resize: int = Field(
        default=1024, ge=640, le=4096, description='Default maximum dimension for image resizing'
    )

    min_model_size: int = Field(
        default=640, description='Minimum model input size (no upscaling below this)'
    )

    # ==========================================================================
    # Cache Configuration
    # ==========================================================================
    embedding_cache_size: int = Field(
        default=1000, description='Maximum number of embeddings to cache'
    )

    embedding_cache_ttl: int = Field(default=3600, description='Embedding cache TTL in seconds')

    affine_cache_size: int = Field(
        default=1000, description='Maximum number of affine matrices to cache'
    )

    # ==========================================================================
    # API Configuration
    # ==========================================================================
    api_title: str = Field(default='OpenProcessor', description='API title for OpenAPI docs')

    api_description: str = Field(
        default='Unified visual search with object detection, face recognition, and CLIP embeddings',
        description='API description for OpenAPI docs',
    )

    api_version: str = Field(default_factory=_read_version, description='API version')

    # ==========================================================================
    # Logging Configuration
    # ==========================================================================
    log_level: str = Field(
        default='INFO', description='Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)'
    )

    json_logs: bool = Field(
        default=True, description='Enable JSON-formatted logs (True for production, False for dev)'
    )

    # ==========================================================================
    # Computed Properties
    # ==========================================================================
    @property
    def max_file_size_bytes(self) -> int:
        """Maximum file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def triton_host(self) -> str:
        """Triton host without port."""
        return self.triton_url.split(':')[0]

    # ==========================================================================
    # Model Configurations (class-level, not from env)
    # ==========================================================================
    models: TritonModelConfig = TritonModelConfig()

    # A bare `.env` in the repo root configures a locally-run process;
    # docker-compose's own .env handling is separate and only covers vars
    # explicitly interpolated into docker-compose.yml (e.g. OP_API_PREFIX).
    model_config = SettingsConfigDict(
        env_prefix='',
        case_sensitive=False,
        extra='ignore',
        env_file='.env',
        env_file_encoding='utf-8',
    )


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance (singleton pattern).

    Returns:
        Settings: Application settings
    """
    return Settings()
