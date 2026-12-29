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
from src.config.env import env_choice, env_optional_str, env_str


def _read_version() -> str:
    """The version the API serves: the build's baked ``OP_BUILD_VERSION`` (a dev build says what it
    is), else the VERSION file at the project root, which the release step bumps."""
    baked = env_optional_str('OP_BUILD_VERSION')
    if baked:
        return baked
    version_file = Path(__file__).resolve().parent.parent.parent / 'VERSION'
    try:
        return version_file.read_text().strip()
    except FileNotFoundError:
        return '0.0.0'


#: The one default detector of photos and of video (``YOLO_MODEL``; in the engine's start list).
DEFAULT_DETECTOR_MODEL = 'yolo26_small_trt'
#: The default before it: still installed, loaded only when a profile or a call names it.
PREVIOUS_DETECTOR_MODEL = 'yolov11_small_trt_end2end'


class ServedModels:
    """Model configurations for visual search pipeline."""

    # Object Detection — default detector for endpoints that don't pass an
    # explicit model_name. Override via YOLO_MODEL env to name another one
    # (an uploaded model or PREVIOUS_DETECTOR_MODEL); every family serves the
    # fused [300, 6] tensor, so any exported engine works interchangeably.
    YOLO_MODEL = env_str('YOLO_MODEL', DEFAULT_DETECTOR_MODEL)

    # Key points: the model of the photo engine's `pose` branch (rows of a box and its key points).
    # Installed by the `pose` model group, never preloaded; it loads on first use
    # (src/clients/model_residency.py `opt_in_models`).
    POSE_MODEL = env_str('OP_POSE_MODEL', 'yolo26_small_pose')

    # Rotated boxes: the model of the photo engine's `obb` branch (the stage `obb`), loaded on first use like the
    # pose model.
    OBB_MODEL = env_str('OP_OBB_MODEL', 'yolo26_small_obb')

    # Classification of the detected boxes (the photo engine's `classify_crops` branch, the stage
    # `classify`): loaded on first use like the pose model. Not a setting yet.
    CLASSIFY_MODEL = 'yolo26_small_cls'

    # Face Detection/Recognition (SCRFD + Umeyama alignment + ArcFace)
    FACE_DETECT_MODEL = env_str('FACE_DETECT_MODEL', 'scrfd_10g_bnkps')
    ARCFACE_MODEL = env_str('ARCFACE_MODEL', 'arcface_w600k_r50')

    # The encoder family of the core routes (/embed, /analyze, /search, core /ingest, core
    # duplicates) and the default of every library project, which may choose the other one
    # (src/services/library/encoder_choice.py): 'pe' (default) or 'mobileclip'. Rows:
    # src/services/core_encoder.py. Workspaces (curation projects) are PE only (env.template).
    CORE_ENCODER: Literal['pe', 'mobileclip'] = env_choice(
        'OP_CORE_ENCODER', ('pe', 'mobileclip'), 'pe'
    )

    # CLIP Embeddings
    CLIP_IMAGE_MODEL = env_str('CLIP_IMAGE_MODEL', 'mobileclip2_s2_image_encoder')
    # The width of that model's vectors: a property of the model, not a setting.
    CLIP_EMBEDDING_DIM = 512
    CLIP_TEXT_MODEL = env_str('CLIP_TEXT_MODEL', 'mobileclip2_s2_text_encoder')

    # OCR
    OCR_DET_MODEL = env_str('OCR_DET_MODEL', 'paddleocr_det_trt_uint8')
    OCR_REC_MODEL = env_str('OCR_REC_MODEL', 'paddleocr_rec_trt_uint8')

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
    Example: LOG_LEVEL=DEBUG python -m src.main
    """

    # ==========================================================================
    # Performance Configuration
    # ==========================================================================
    max_file_size_mb: int = Field(default=50, description='Maximum upload file size in MB')

    slow_request_threshold_ms: int = Field(
        default=100, description='Log requests slower than this threshold'
    )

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
    def api_version(self) -> str:
        """The served version: ``OP_BUILD_VERSION`` or the VERSION file, never a separate setting."""
        return _read_version()

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    # ==========================================================================
    # Model Configurations (class-level, not from env)
    # ==========================================================================
    models: ServedModels = ServedModels()

    # A bare `.env` in the repo root configures a locally-run process;
    # docker-compose's own .env handling is separate and only covers vars
    # explicitly interpolated into docker-compose.yml.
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
