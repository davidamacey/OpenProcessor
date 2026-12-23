"""Run one unsaved open-vocabulary target on one image and report every
candidate with what selection did with it (``POST /open_vocab/test``).

It is the read-only half of the real pass
(:func:`~src.services.curation.open_vocab_run.plan_open_vocab_image`), so a
test shows exactly what a run would keep. Nothing is written: no item, no
class, no status.
"""

from __future__ import annotations

import base64
import binascii
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services import engine_inference
from src.services.curation.open_vocab_run import (
    GateContext,
    SegmenterFrame,
    load_stored_frame,
    plan_open_vocab_image,
)
from src.services.detection.open_vocab_set import decode_open_vocab_set
from src.services.detection.segmenter_gate import RUN, GateDecision


if TYPE_CHECKING:
    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.open_vocab_gate import VlmVisibleFn
    from src.services.curation.open_vocab_run import SegmentImage

#: Largest uploaded image (decoded bytes) a test accepts.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
_JPEG_QUALITY = 90
#: The name of the one rendition an uploaded image is cut to (the engine returns it in plan order).
_UPLOAD_RENDITION = 'segmenter'


class TrialImageError(ValueError):
    """The image to test on could not be loaded (maps to a 4xx)."""


@dataclass
class TrialHit:
    bbox_norm: tuple[float, float, float, float]
    score: float
    mask_polygon: tuple[tuple[float, float], ...] | None
    selected: bool
    drop_reason: str | None


@dataclass
class TrialOutcome:
    width: int
    height: int
    gate: GateDecision
    hits: list[TrialHit]
    elapsed_ms: float


async def decode_upload(image_base64: str, max_side: int) -> SegmenterFrame:
    """The uploaded image for the segmenter: one engine call that decodes it and answers its size
    and a JPEG whose long side is at most ``max_side`` (never enlarged). The engine refuses a
    picture over its size limit before it decodes the pixels.

    Raises:
        TrialImageError: not base64, over :data:`MAX_UPLOAD_BYTES`, or not an image the engine takes.
        EngineUnavailableError: the engine is down or busy (the app answers 503).
    """
    try:
        data = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise TrialImageError('image_base64 is not valid base64') from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise TrialImageError(f'the uploaded image is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB')
    plan = wire.EnginePlan(
        branches=(),
        derivatives=(wire.RenditionSpec(_UPLOAD_RENDITION, max_side, _JPEG_QUALITY),),
    )
    try:
        engine = await engine_inference.run(
            data, plan, deadline_s=engine_inference.REQUEST_DEADLINE_S, for_person=True
        )
    except engine_inference.ImageRejectedError as exc:
        if exc.too_large:
            raise TrialImageError('the uploaded image is too large to decode') from exc
        raise TrialImageError('the uploaded bytes are not a readable image') from exc
    [jpeg] = engine.outputs[engine_out.DERIVATIVE_JPEGS]
    return SegmenterFrame(jpeg, engine.width, engine.height)


async def load_stored_image(photo: StoredPhoto, max_side: int) -> SegmenterFrame:
    """The stored photo for the segmenter (the engine's whole-frame cut); ``DerivedBusyError``
    when the engine cannot write it now."""
    try:
        return await load_stored_frame(photo, max_side)
    except ValueError as exc:
        raise TrialImageError(str(exc)) from exc


async def run_open_vocab_test(
    *,
    photo_key: int | None,
    frame: SegmenterFrame,
    target_body: dict[str, Any],
    image_max_side: int,
    dedup_iou: float,
    gating: dict[str, Any],
    segment: SegmentImage,
    vlm_visible: VlmVisibleFn | None = None,
) -> TrialOutcome:
    """``photo_key`` is the stored photo the trial runs on (its items take part in the dedup), ``None``
    for an uploaded picture. Raises ``SegmenterCallError`` when the segmenter cannot answer."""
    ov = decode_open_vocab_set(
        'draft',
        {
            'targets': [{**target_body, 'enabled': True}],
            'image_max_side': image_max_side,
            'dedup_iou': dedup_iou,
            'gating': gating,
        },
    )
    started = time.monotonic()
    plan = await plan_open_vocab_image(
        photo_key,
        frame.jpeg,
        ov,
        ov.targets,
        segment=segment,
        gate=GateContext(vlm_visible=vlm_visible),
    )
    gate = plan.skipped[0][1] if plan.skipped else RUN
    hits = [
        TrialHit(h.candidate.bbox_norm, h.candidate.score, h.candidate.mask_polygon, True, None)
        for h in plan.selection.kept
    ] + [
        TrialHit(h.candidate.bbox_norm, h.candidate.score, h.candidate.mask_polygon, False, reason)
        for h, reason in plan.selection.dropped
    ]
    hits.sort(key=lambda t: -t.score)
    return TrialOutcome(
        width=frame.width,
        height=frame.height,
        gate=gate,
        hits=hits,
        elapsed_ms=round((time.monotonic() - started) * 1000, 1),
    )


__all__ = [
    'MAX_UPLOAD_BYTES',
    'TrialHit',
    'TrialImageError',
    'TrialOutcome',
    'decode_upload',
    'load_stored_image',
    'run_open_vocab_test',
]
