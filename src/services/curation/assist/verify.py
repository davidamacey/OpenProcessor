"""The ``verify`` action: the VLM judges, box by box, whether a stored box is a real region, and
each verdict is written as a machine row of the box.

One region crop is sent per box still open to a machine verdict (``proposed`` or ``accepted``, never
one a person made or an import wrote); a box the VLM gave no usable answer for is left untouched
for a retry, never written as rejected. The write plans against the boxes as the fold holds them
under the item locks (:func:`~src.services.curation.region_verify.plan_verify`), so a box a person
moved or rejected during the calls is left alone. A verdict is a machine row and the fold ranks a
person's claim above it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.items import lock_items
from src.db.repos.region_fp_rows import item_box_rows
from src.db.session import async_session_factory, project_tx
from src.domain.region_boxes import box4
from src.services.curation.assist.box_rows import read_item_boxes
from src.services.curation.assist.chunk import ChunkOutcome
from src.services.curation.image_serving import derived_photo
from src.services.curation.region_verify import BoxVerdict, box_is_open, box_is_owned, plan_verify
from src.services.curation.vlm_batch import CropRequest, vlm_crop_jpegs
from src.services.curation.vlm_record_write import read_crops
from src.services.labeling.vlm_models import RegionCrop, VlmRequestRejectedError
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

logger = get_logger(__name__)

VERIFY_ANALYSER_VERSION = '1'


async def write_verdicts(
    verdicts: Mapping[int, Sequence[BoxVerdict]], *, model: str, pack_stamp: str
) -> tuple[int, int]:
    """Store ``{item_key: verdicts}`` as machine rows, planned under the item locks. Returns
    ``(boxes written, verdicts left unwritten)``."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        locked = await lock_items(session, verdicts)
        if not locked:
            return 0, sum(len(v) for v in verdicts.values())
        analyser = await get_or_create_analyser(
            session,
            kind='vlm',
            name=model,
            version=VERIFY_ANALYSER_VERSION,
            params={'action': 'assist_verify', 'prompt_pack': pack_stamp},
        )
        plan = plan_verify(
            await item_box_rows(session, locked),
            {k: verdicts[k] for k in locked},
            analyser,
        )
        if plan.writes:
            await apply(
                session,
                project,
                results=plan.writes,
                item_keys=plan.item_keys,
                context=await fold_context(session, project),
            )
    held = set(locked)
    gone = sum(len(v) for k, v in verdicts.items() if k not in held)
    return plan.applied, plan.locked + gone


async def verify_chunk(
    labeler: Any,
    ids: list[str],
    *,
    box_ids: dict[str, list[str]] | None,
    pack_stamp: str,
) -> ChunkOutcome:
    """Verify the boxes of ``ids`` (only ``box_ids[crop_id]`` when given)."""
    out = ChunkOutcome()
    crops_by_id = await read_crops(ids)
    boxes = await read_item_boxes([c.item_key for c in crops_by_id.values()])
    verdicts_by_key: dict[int, list[BoxVerdict]] = {}
    refusals: list[VlmRequestRejectedError] = []
    endpoint_refusal: VlmRequestRejectedError | None = None
    for crop_id in ids:
        source = crops_by_id.get(crop_id)
        if source is None:
            continue
        wanted: Collection[str] | None = None if box_ids is None else box_ids.get(crop_id, [])
        rows = [b for b in boxes.get(source.item_key, []) if wanted is None or b.box_id in wanted]
        out.verify_locked += sum(1 for b in rows if box_is_owned(b))
        try:
            photo = derived_photo(source.photo)
        except RequestRejectedError:
            logger.warning('assist_verify_root_unreachable', crop_id=crop_id)
            continue
        open_boxes = [b for b in rows if box_is_open(b)]
        jpegs = await vlm_crop_jpegs([CropRequest(b.box_id, photo, b.bbox) for b in open_boxes])
        for box in open_boxes:
            jpeg = jpegs.get(box.box_id)
            if jpeg is None:
                logger.warning('assist_verify_thumb_failed', crop_id=crop_id, box_id=box.box_id)
                out.unreadable += 1
                continue
            if endpoint_refusal is not None:  # no further call: it would be refused too
                out.failed += 1
                continue
            try:
                verdict = await labeler.verify_region(RegionCrop(crop_id=crop_id, jpeg_bytes=jpeg))
            except VlmRequestRejectedError as exc:
                logger.warning('assist_verify_refused', crop_id=crop_id, box_id=box.box_id)
                if exc.may_be_the_picture:
                    refusals.append(exc)
                else:
                    endpoint_refusal = exc
                out.failed += 1
                continue
            if verdict is None:
                out.failed += 1
                continue
            out.verify_boxes += 1
            out.verify_accepted += int(bool(verdict.is_region))
            out.verify_rejected += int(not verdict.is_region)
            verdicts_by_key.setdefault(source.item_key, []).append(
                BoxVerdict(
                    box_id=box.box_id,
                    bbox_norm=box4(box.bbox),
                    is_region=bool(verdict.is_region),
                    confidence=verdict.confidence,
                    reason=verdict.reason,
                )
            )
    # A refusal costs only the boxes it hit: the verdicts already given are written. With none
    # given, a refusal of the endpoint fails the run, and so do refused pictures when the same
    # request with a neutral one is refused too.
    if not out.verify_boxes:
        if endpoint_refusal is not None:
            raise endpoint_refusal
        if refusals and not await labeler.accepts_a_picture(refusals[0].request_params):
            raise refusals[0]
    if verdicts_by_key:
        _written, skipped = await write_verdicts(
            verdicts_by_key, model=labeler.identity.model, pack_stamp=pack_stamp
        )
        out.verify_locked += skipped
    return out


__all__ = ['VERIFY_ANALYSER_VERSION', 'verify_chunk', 'write_verdicts']
