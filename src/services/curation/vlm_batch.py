"""The VLM label batch route's work, run by the ``vlm_label_batch`` job handler.

Moved out of the route so a worker runs it. A project without classes or an endpoint that answered
nothing is a *result* (``no_classes``, ``vlm_unreachable``), not a failure, so the caller backs off as
it always did.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config import get_curation_config
from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos.vlm_work import sendable_crop_ids
from src.db.session import async_session_factory, project_tx
from src.domain.job_failure import JobFailedError
from src.services.curation.derived_files import (
    CropCut,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_keys,
    derived_bytes,
)
from src.services.curation.vlm_class_batch import (
    chunk_crops,
    class_context,
    opinions_from_predictions,
)
from src.services.curation.vlm_record_write import read_crops, write_vlm_opinions
from src.services.labeling.vlm_models import VlmRequestRejectedError
from src.utils.task_group import run_settled


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

logger = get_logger(__name__)

#: Cap of the long side of the crops sent to a VLM: a crop goes at its source size up to it. The largest
#: square no pinned or hosted model reduces much or at all: 1,369 tokens at Claude's 28 px patch (its standard
#: tier resizes above 1,568, https://platform.claude.com/docs/en/build-with-claude/vision-coordinates), 1,024 of
#: the 2,500 patches of OpenAI's `high` detail (https://developers.openai.com/api/docs/guides/images-vision), and
#: about what the catalog's fixed-budget models resize every image to (280 tokens of 48 px, a 3:2 crop at 983 x 655).
VLM_CROP_SIZE = 1024
#: A crop with a shorter long side is enlarged to this by the engine. Enlarging adds no detail; it is for the
#: models that do not enlarge themselves: Claude's page warns of images "under 200 pixels", and Qwen2.5-VL and the
#: OpenAI models take a small image as a handful of patches. Qwen3-VL enlarges to 256 x 256 pixels in area
#: (`shortest_edge` 65536) and a fixed-budget model to its budget, so for them it changes little.
VLM_CROP_MIN_SIDE = 256
#: Why a photo's crops could not be made: a file that is gone or unreadable, or a box the key rule
#: refuses. A busy engine is not in the list: it is the caller's retry, never a missing crop.
_UNREADABLE = (FileNotFoundError, DerivedRenderError, ValueError, OSError)


def vlm_crop_size() -> int:
    """The VLM payload's long edge: ``vlm_crop_max_side`` when set, else :data:`VLM_CROP_SIZE`."""
    return get_curation_config().vlm_crop_max_side or VLM_CROP_SIZE


@dataclass(frozen=True)
class CropRequest:
    """One crop to read: the caller's name for it, the photo it is cut from and its normalised box."""

    key: str
    photo: DerivedPhoto
    box: Sequence[float]


def _read_all(keys: Sequence[str]) -> list[bytes]:
    return [derived_bytes(key) for key in keys]


async def _photo_jpegs(
    group: Sequence[CropRequest], min_side: int, max_side: int
) -> dict[str, bytes]:
    """The crops of one photo: one engine call for the files that are missing."""
    keys = await crop_store_keys(
        group[0].photo,
        [
            CropCut((r.box[0], r.box[1], r.box[2], r.box[3]), min_side=min_side, max_side=max_side)
            for r in group
        ],
    )
    blobs = await asyncio.to_thread(_read_all, keys)
    return {r.key: blob for r, blob in zip(group, blobs, strict=True)}


async def crop_jpegs(
    requests: Sequence[CropRequest], *, max_side: int, min_side: int = 0
) -> dict[str, bytes]:
    """The JPEG of each requested crop, by its request key, long side at most ``max_side`` (0 = the
    source size) and enlarged to ``min_side`` when shorter. The crops of one photo are one ``crop_store_keys`` call. A crop that cannot be
    made is left out and logged; a busy engine raises :class:`DerivedBusyError`."""
    by_photo: dict[str, list[CropRequest]] = {}
    for request in requests:
        by_photo.setdefault(request.photo.image_id, []).append(request)
    groups = list(by_photo.values())
    outcomes = await run_settled([_photo_jpegs(group, min_side, max_side) for group in groups])
    found: dict[str, bytes] = {}
    for group, outcome in zip(groups, outcomes, strict=True):
        if isinstance(outcome, dict):
            found.update(outcome)
        elif isinstance(outcome, _UNREADABLE):
            logger.warning(
                'crop_jpegs_unreadable', image_id=group[0].photo.image_id, error=str(outcome)
            )
        else:
            raise outcome
    return found


async def vlm_crop_jpegs(
    requests: Sequence[CropRequest], *, at_most: int | None = None
) -> dict[str, bytes]:
    """:func:`crop_jpegs` at the VLM payload size, or ``at_most`` when that is smaller (the labeler's
    ``crop_max_side``); a set cap below the minimum side wins over it."""
    size = vlm_crop_size()
    cap = size if at_most is None else min(size, at_most)
    return await crop_jpegs(requests, min_side=min(VLM_CROP_MIN_SIDE, cap), max_side=cap)


def unanswered(predictions: Sequence[Any]) -> bool:
    """No crop got an answer: the endpoint is down. Nothing is written, so every crop stays
    pending and the caller backs off instead of retrying hot."""
    return bool(predictions) and all(p.failure == 'request_failed' for p in predictions)


@asynccontextmanager
async def fail_on_rejection(labeler: Any) -> AsyncIterator[None]:
    """An HTTP 4xx the labeler raises (not one picture's own) is a configuration error, not an
    outage: fail the job with the status, the provider's message and the endpoint, so nothing
    reports success."""
    try:
        yield
    except VlmRequestRejectedError as exc:
        slug = labeler.identity.endpoint_ref.rpartition('@')[0] or labeler.identity.endpoint_ref
        msg = f'endpoint {slug!r} rejected the request (HTTP {exc.status}): {exc.upstream_message}'
        raise JobFailedError('vlm_request_rejected', msg) from exc


async def _sendable(crop_ids: Sequence[str]) -> list[str]:
    """The wire ids among ``crop_ids`` a class answer may be asked for: no spend on an item whose
    class is locked, or on a holdout, excluded or deleted one (a person's box does not lock the class)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await sendable_crop_ids(session, project, crop_ids)


async def run_label_batch(labeler: Any, crop_ids: Sequence[str]) -> dict[str, Any]:
    """Label ``crop_ids`` (at most 64) and store the answers as class opinions; the route's former
    body. No session is held across the VLM call: the ids are filtered and the crops read, the
    sessions close, the model answers, and the writer opens its own."""
    ctx = await class_context(labeler, revision=None)
    if not ctx.class_names:
        # A fresh project: the VLM worker already has unlabelled items to send, but there is
        # nothing to label them as yet.
        return {'no_classes': True}
    crops_by_id = await read_crops(await _sendable(crop_ids))
    crops = await chunk_crops(crops_by_id, ctx)
    if not crops:
        return {'predicted': 0, 'updated': 0}
    # The open-vocabulary path lets the VLM flag genuinely-unknown items instead of
    # silently snapping them to the wrong class.
    async with fail_on_rejection(labeler):
        predictions = await labeler.label_or_propose_batch(crops, ctx.class_names)
    if unanswered(predictions):
        return {
            'vlm_unreachable': True,
            'message': f'the VLM endpoint {labeler.identity.endpoint_ref} did not answer',
        }
    rows, proposals = opinions_from_predictions(predictions, ctx)
    written = await write_vlm_opinions(ctx, rows, crops_by_id) if rows else 0
    logger.info(
        'curation_vlm_force_fit_bypass',
        attempted=ctx.force_fit_bypass['attempted'],
        low_conf_skipped=ctx.force_fit_bypass['low_conf_skipped'],
    )
    refused = sum(1 for p in predictions if p.failure == 'refused')
    return {
        'predicted': len(predictions),
        'updated': written,
        # Replies with no class: the attempt is recorded, no class opinion.
        'empty_answers': sum(1 for r in rows.values() if r['outcome'] == 'empty') - refused,
        # Pictures the provider refused: recorded the same way, so not sent again for a while.
        'refused_pictures': refused,
        'new_class_proposals': proposals,
        'force_fit_bypass': dict(ctx.force_fit_bypass),
    }
