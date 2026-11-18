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
import io
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError

from src.services.curation.open_vocab_run import (
    GateContext,
    SegmenterFrame,
    load_stored_frame,
    plan_open_vocab_image,
)
from src.services.detection.open_vocab_set import decode_open_vocab_set
from src.services.detection.segmenter_gate import RUN, GateDecision


if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch

    from src.services.curation.open_vocab_gate import VlmVisibleFn
    from src.services.curation.open_vocab_run import SegmentImage

#: Largest uploaded image (decoded bytes) a test accepts.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
#: Longest accepted side, in pixels, of an image under test (16K: out-of-memory guard).
MAX_IMAGE_DIMENSION = 16384
_JPEG_QUALITY = 90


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


def _segmenter_jpeg(img: Image.Image, max_side: int) -> bytes:
    """JPEG of ``img``, scaled down (never up) so its long side is at most ``max_side``."""
    img = img.convert('RGB')
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=_JPEG_QUALITY)
    return buf.getvalue()


def decode_upload(image_base64: str, max_side: int) -> SegmenterFrame:
    try:
        data = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise TrialImageError('image_base64 is not valid base64') from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise TrialImageError(f'the uploaded image is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB')
    try:
        img = Image.open(io.BytesIO(data))
        if max(img.size) > MAX_IMAGE_DIMENSION:
            raise TrialImageError(
                f'the uploaded image is too large: {img.width}x{img.height} '
                f'(longest side is capped at {MAX_IMAGE_DIMENSION} pixels)'
            )
        img.load()
    except Image.DecompressionBombError as exc:
        raise TrialImageError('the uploaded image is too large to decode') from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise TrialImageError('the uploaded bytes are not a readable image') from exc
    return SegmenterFrame(_segmenter_jpeg(img, max_side), img.width, img.height)


async def load_stored_image(
    image_id: str, image_doc: dict[str, Any], max_side: int
) -> SegmenterFrame:
    """The stored photo for the segmenter (the engine's whole-frame cut); ``DerivedBusyError``
    when the engine cannot write it now."""
    try:
        return await load_stored_frame(image_id, image_doc, max_side)
    except ValueError as exc:
        raise TrialImageError(str(exc)) from exc


async def run_open_vocab_test(
    opensearch: AsyncOpenSearch,
    *,
    image_id: str,
    frame: SegmenterFrame,
    target_body: dict[str, Any],
    image_max_side: int,
    dedup_iou: float,
    gating: dict[str, Any],
    segment: SegmentImage,
    vlm_visible: VlmVisibleFn | None = None,
) -> TrialOutcome:
    """Raises ``SegmenterCallError`` when the segmenter cannot answer."""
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
        opensearch,
        image_id,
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
