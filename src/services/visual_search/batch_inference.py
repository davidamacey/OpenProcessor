"""Per-image inference for a batch: one frame-engine call per image (detections with their crop
vectors, the frame vector, faces and text), mapped to the result dict the documents are built from."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from src.services import engine_inference
from src.utils.task_group import run_all
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Engine calls of one batch in flight at once.
BATCH_CONCURRENCY = 8


def _failed(reason: str) -> dict[str, Any]:
    return {'error': reason, 'num_dets': 0, 'num_faces': 0, 'num_texts': 0}


async def infer_one(
    photo: engine_inference.Photo,
    *,
    enable_detection: bool,
    enable_clip: bool,
    enable_faces: bool,
    enable_ocr: bool,
) -> dict:
    """Run the enabled pipelines on one image in one engine call.

    A picture the engine cannot read, or a stage that failed, is an ``error`` result of this image;
    an engine that is down or busy raises (the request's 503).
    """
    result: dict = {'num_dets': 0, 'num_faces': 0, 'num_texts': 0, 'global_embedding': []}
    if not (enable_detection or enable_clip or enable_faces or enable_ocr):
        return result
    try:
        products = await engine_inference.core_products(
            photo,
            'ingest_core',
            detect=enable_detection,
            crops=enable_detection,
            frame=enable_clip,
            faces=enable_faces,
            face_embed=enable_faces,
            ocr=enable_ocr,
        )
    except (engine_inference.ImageRejectedError, UpstreamError) as exc:
        logger.error(f'Unified pipeline inference failed: {exc}')
        return _failed(str(exc))
    if products.faces_error is not None:
        return _failed(products.faces_error)
    result['orig_shape'] = (products.height, products.width)
    if products.detection is not None:
        found = products.detection
        result.update(
            {
                'num_dets': found.get('num_dets', 0),
                'boxes': found.get('boxes', []),
                'scores': np.asarray(found.get('scores', [])).tolist(),
                'classes': np.asarray(found.get('classes', [])).tolist(),
                'normalized_boxes': found.get('normalized_boxes', []),
                'box_embeddings': found.get('box_embeddings', []),
            }
        )
    if products.frame is not None:
        result['global_embedding'] = products.frame
    if products.faces is not None:
        faces = products.faces
        result.update(
            {
                'num_faces': faces.get('num_faces', 0),
                'face_boxes': faces.get('face_boxes', []),
                'face_landmarks': faces.get('face_landmarks', []),
                'face_scores': faces.get('face_scores', []),
                'face_embeddings': faces.get('face_embeddings', []),
                'face_quality': faces.get('face_quality', []),
            }
        )
    if products.ocr is not None and products.ocr.get('status') == 'success':
        text = products.ocr
        result.update(
            {
                'num_texts': text.get('num_texts', 0),
                'texts': text.get('texts', []),
                'text_boxes': text.get('boxes', []),
                'text_boxes_normalized': text.get('boxes_normalized', []),
                'text_det_scores': text.get('det_scores', []),
                'text_rec_scores': text.get('rec_scores', []),
            }
        )
    return result


async def infer_batch(photos: Sequence[engine_inference.Photo], **pipelines: bool) -> list[dict]:
    """Run the unified pipeline on a batch of images, ``BATCH_CONCURRENCY`` engine calls at a time."""
    slots = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def one(photo: engine_inference.Photo) -> dict:
        async with slots:
            return await infer_one(photo, **pipelines)

    return await run_all([one(p) for p in photos])
