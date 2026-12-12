"""The embed pass on the engine: a stored photo is decoded once by the frame engine and its stored
boxes are embedded there.

Every photo is sent to the frame engine (which decodes any image) by its stored key with its
stored ``bbox_norm`` boxes (the ``boxes`` input of protocol version 1, a plan of ``embed_frame``
and ``embed_crops``): the engine decodes it once (nvJPEG, EXIF orientation), cuts each box and
returns the whole-frame vector and one vector per box. Only vectors come back.

Fail closed: an engine that cannot take the call raises :class:`EngineUnavailableError` (the
request answers 503 ``engine_unavailable``, the job fails with that text); a photo the engine
cannot read answers ``None`` (counted ``missing_image``); an answer with the wrong row count is a
``ValueError``. There is no other decode path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients.pe_encoder import _l2_normalize
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.decode_route import GPU
from src.services.curation.ingest_gpu_decode import (
    EngineFailure,
    call_engine,
    crop_embed_spec,
    embed_spec,
    engine_failure_kind,
    engine_ready,
    require_engine_stage,
)
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE
from src.services.curation.ops_metrics import count_decode_route
from src.services.library.encoder_choice import project_encoder


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.content_ref import PhotoFile
    from src.services.curation.ingest import CurationIngestService


@dataclass(frozen=True)
class GpuEmbedRoute:
    """The frame-engine pool the embed pass sends photos to."""

    frame_engine: Any


@dataclass(frozen=True)
class EmbedSpecs:
    """The frame and crop encoders a call embeds with, when the caller names them (the re-index
    job binds no project, so it cannot ask the bound project's kind). A space is of one target, so
    a caller names the one it needs; the call refuses (``ValueError``) to embed with the other."""

    frame: wire.EmbedSpec | None = None
    crop: wire.CropEmbedSpec | None = None


@dataclass(frozen=True)
class StoredBoxVectors:
    """L2-normalized vectors of one photo: the whole frame (``None`` when not asked) and one row per
    box sent, in order."""

    frame: np.ndarray | None
    boxes: np.ndarray


async def gpu_embed_route(service: CurationIngestService) -> GpuEmbedRoute:
    """The route of ``service``'s frame engine.

    Raises:
        EngineUnavailableError: no engine client, a letterbox fill that is not one grey, or an
            engine that is not ready.
    """
    require_engine_stage(service)
    if not await engine_ready(service):
        msg = 'the image engine is not ready; retry later'
        raise EngineUnavailableError(msg)
    return GpuEmbedRoute(service.frame_engine)


def app_embed_route() -> GpuEmbedRoute | None:
    """The route of the running app's frame-engine pool, or ``None`` before it is open: what an
    edit request embeds through (the engine call itself is the readiness check)."""
    from src.app.resources import AppResources

    pool = AppResources.frame_engine_pool
    return None if pool is None else GpuEmbedRoute(pool)


async def embed_on_gpu(
    route: GpuEmbedRoute,
    data: bytes | PhotoFile,
    boxes: Sequence[Sequence[float]],
    *,
    frame: bool = True,
    specs: EmbedSpecs | None = None,
) -> StoredBoxVectors | None:
    """The vectors of the photo ``data``: its whole frame when ``frame`` and one row per box of
    ``boxes`` (stored ``bbox_norm``); ``None`` when the engine cannot read the photo.

    The encoders are ``specs`` when given, else the bound project's (a library's own choice, a
    workspace's PE).

    Raises:
        EngineUnavailableError: the engine is overloaded or the call failed.
        ValueError: the engine answered a different number of rows than boxes sent.
    """
    rows = np.asarray(boxes, np.float64).reshape(-1, 4)
    branches = (*(('embed_frame',) if frame else ()), *(('embed_crops',) if len(rows) else ()))
    if specs is None:
        encoder = await project_encoder()
        specs = EmbedSpecs(
            frame=embed_spec(encoder) if frame else None,
            crop=crop_embed_spec(encoder) if len(rows) else None,
        )
    if (frame and specs.frame is None) or (len(rows) and specs.crop is None):
        msg = 'the encoder specs of this call do not name the encoder it needs'
        raise ValueError(msg)
    plan = wire.EnginePlan(
        branches=branches,
        embed=specs.frame if frame else None,
        crop_embed=specs.crop if len(rows) else None,
    )
    answer = await call_engine(
        route.frame_engine, data, plan, rows if len(rows) else None, caller='reprocess_embed'
    )
    if isinstance(answer, EngineFailure):
        if engine_failure_kind(answer) == ERROR_KIND_ENGINE_UNAVAILABLE:
            raise EngineUnavailableError(answer.detail)
        return None
    whole = (
        _l2_normalize(answer.outputs[engine_out.WHOLE_EMBEDDING].astype(np.float32))
        if frame
        else None
    )
    vectors = np.zeros((0, 0), np.float32)
    if len(rows):
        vectors = _l2_normalize(answer.outputs[engine_out.CROP_EMBEDDINGS].astype(np.float32))
        if vectors.ndim != 2 or vectors.shape[0] != rows.shape[0]:
            msg = f'the engine answered {vectors.shape} embeddings for {rows.shape[0]} boxes'
            raise ValueError(msg)
    count_decode_route(GPU, 'reprocess')
    return StoredBoxVectors(frame=whole, boxes=vectors)


__all__ = [
    'EmbedSpecs',
    'GpuEmbedRoute',
    'StoredBoxVectors',
    'app_embed_route',
    'embed_on_gpu',
    'gpu_embed_route',
]
