"""The VLM batch routes' work, run by the job handlers: label a list of crops, verify region crops.

Moved out of the routes so a worker runs it (``vlm_label_batch`` and ``vlm_verify_region_batch``
jobs). A project without classes or an endpoint that answered nothing is a *result*
(``no_classes``, ``vlm_unreachable``), not a failure, so the caller backs off as it always did.
Region images reach the job through the storage seam, never through ``jobs.params``.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients.storage.roots import RootedStore
from src.config import get_curation_config
from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project_id
from src.config.storage import staging_dir
from src.core.logging import get_logger
from src.db.repos.vlm_work import sendable_crop_ids
from src.db.session import async_session_factory, project_tx
from src.domain.job_failure import JobFailedError
from src.domain.storage_keys import make_key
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

STAGING_ROOT = 'staging'
STAGING_DIR = 'vlm_batch'

#: Long edge of the crops sent to a VLM by the label and region routes.
VLM_CROP_SIZE = 224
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


async def _photo_jpegs(group: Sequence[CropRequest], max_side: int) -> dict[str, bytes]:
    """The crops of one photo: one engine call for the files that are missing."""
    keys = await crop_store_keys(
        group[0].photo,
        [CropCut((r.box[0], r.box[1], r.box[2], r.box[3]), max_side=max_side) for r in group],
    )
    blobs = await asyncio.to_thread(_read_all, keys)
    return {r.key: blob for r, blob in zip(group, blobs, strict=True)}


async def crop_jpegs(requests: Sequence[CropRequest], *, max_side: int) -> dict[str, bytes]:
    """The JPEG of each requested crop, by its request key, long side at most ``max_side`` (0 = the
    source size). The crops of one photo are one ``crop_store_keys`` call. A crop that cannot be
    made is left out and logged; a busy engine raises :class:`DerivedBusyError`."""
    by_photo: dict[str, list[CropRequest]] = {}
    for request in requests:
        by_photo.setdefault(request.photo.image_id, []).append(request)
    groups = list(by_photo.values())
    outcomes = await run_settled([_photo_jpegs(group, max_side) for group in groups])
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


async def vlm_crop_jpegs(requests: Sequence[CropRequest]) -> dict[str, bytes]:
    """:func:`crop_jpegs` at the VLM payload size."""
    return await crop_jpegs(requests, max_side=vlm_crop_size())


def unanswered(predictions: Sequence[Any]) -> bool:
    """No crop got an answer: the endpoint is down. Nothing is written, so every crop stays
    pending and the caller backs off instead of retrying hot."""
    return bool(predictions) and all(p.failure == 'request_failed' for p in predictions)


@asynccontextmanager
async def fail_on_rejection(labeler: Any) -> AsyncIterator[None]:
    """An HTTP 4xx from the provider is a configuration error, not an outage: fail the job with
    the status, the provider's message and the endpoint, so nothing reports success."""
    try:
        yield
    except VlmRequestRejectedError as exc:
        slug = labeler.identity.endpoint_ref.rpartition('@')[0] or labeler.identity.endpoint_ref
        msg = f'endpoint {slug!r} rejected the request (HTTP {exc.status}): {exc.upstream_message}'
        raise JobFailedError('vlm_request_rejected', msg) from exc


def staging_store() -> RootedStore:
    """The deployment-wide staging root (not a project's), so the route, the handler and the
    unbound sweep all see one place."""
    return RootedStore({STAGING_ROOT: staging_dir(base_curation_config())})


def staging_prefix(batch_id: str) -> str:
    return make_key(STAGING_ROOT, STAGING_DIR, batch_id)


def stage_images(batch_id: str, images: Sequence[bytes]) -> list[str]:
    """Write ``images`` under the batch's prefix; the key of each, in order."""
    store = staging_store()
    keys = []
    for index, data in enumerate(images):
        key = make_key(STAGING_ROOT, STAGING_DIR, batch_id, f'{index:04d}.jpg')
        store.write_atomic(key, data)
        keys.append(key)
    return keys


def read_staged(key: str) -> bytes:
    with staging_store().open_read(key) as handle:
        return handle.read()


def drop_staged(batch_id: str) -> int:
    return staging_store().delete_prefix(staging_prefix(batch_id))


def new_batch_id() -> str:
    return uuid.uuid4().hex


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
    return {
        'predicted': len(predictions),
        'updated': written,
        # Replies with no class: the attempt is recorded, no class opinion.
        'empty_answers': sum(1 for r in rows.values() if r['outcome'] == 'empty'),
        'new_class_proposals': proposals,
        'force_fit_bypass': dict(ctx.force_fit_bypass),
    }


async def run_verify_region_batch(labeler: Any, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify the staged region crops of ``items`` (``crop_id``, ``key``, ``candidate_text``).

    A ``crop_id`` the VLM gave no verdict for is left out of ``results``, never turned into a
    reject; the caller diffs the result against what it sent and retries the rest."""
    from src.services.labeling.vlm_models import RegionCrop

    crops = [RegionCrop(crop_id=i['crop_id'], jpeg_bytes=read_staged(i['key'])) for i in items]
    async with fail_on_rejection(labeler):
        verdicts = await labeler.verify_region_batch(crops)
    by_id = {v.crop_id: v for v in verdicts}
    results = []
    for item in items:
        verdict = by_id.get(item['crop_id'])
        if verdict is None:
            continue
        results.append(
            {
                'crop_id': verdict.crop_id,
                'is_region': verdict.is_region,
                'confidence': verdict.confidence,
                'reason': verdict.reason,
                'candidate_text': item.get('candidate_text'),
            }
        )
    return {'results': results}
