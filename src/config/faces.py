"""The deployment-wide face switch (#379).

Read live on every call (no module constant), like ``OP_SEMANTIC_SEARCH_ENABLED``,
so a test can ``monkeypatch.setenv`` it. A malformed value raises ``EnvError``
rather than guessing: an unreadable privacy switch must not default to on.
"""

from __future__ import annotations

from src.config.env import env_bool
from src.config.settings import TritonModelConfig


class FacesDisabledError(RuntimeError):
    """A face operation was asked for while OP_FACES_ENABLED=false."""

    def __init__(self) -> None:
        super().__init__('face models are off in this deployment (OP_FACES_ENABLED=false)')


def faces_enabled() -> bool:
    return env_bool('OP_FACES_ENABLED', default=True)


def require_faces() -> None:
    """Raise ``FacesDisabledError`` when faces are off. A plain zero-argument callable so
    a router can use it as a FastAPI dependency while this module stays free of fastapi."""
    if not faces_enabled():
        raise FacesDisabledError


# The frame engine's uint8 variants of the two face models: served beside the FP32 pair, so faces off drops them too.
FRAME_ENGINE_FACE_DETECTOR = 'scrfd_10g_bnkps_uint8'
FRAME_ENGINE_FACE_RECOGNISER = 'arcface_w600k_r50_uint8'
#: The face landmarker's two models (the expression scores of the photo engine); served on the engine's own executor.
FRAME_ENGINE_FACE_LANDMARKER = 'facemesh_v2'
FRAME_ENGINE_FACE_BLENDSHAPES = 'blendshape_v2'
FRAME_ENGINE_FACE_MODELS = frozenset({FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER})


# The side of the square the face recogniser takes (the aligned 112 px face crop).
FACE_INPUT_SIZE = 112
# The catalogue version of the face space a library project is created with: (model key, version).
FACE_SPACE_ENCODER = ('arcface_w600k_r50', 1)


def face_model_names() -> frozenset[str]:
    return (
        frozenset({TritonModelConfig.FACE_DETECT_MODEL, TritonModelConfig.ARCFACE_MODEL})
        | FRAME_ENGINE_FACE_MODELS
    )
