"""A person moves or resizes an item's box, and undoes it, as claims.

A move is one operation of one ``geometry_set`` claim and a ``box_deleted`` for each region box the
person agreed to drop. The editor's revision is compared with the folded item's inside the same
transaction as the write, under the photo's item locks, so two editors holding the same revision
cannot both win: the second reads the first's committed claim, sees another revision and gets the
409 (:func:`~src.services.record.human.run_one` rolls its operation row back). An undo withdraws the
newest operation that holds a live geometry claim, whole, so the boxes it dropped come back with the
old box; it is refused when a box or region claim was written after the move that dropped some.
Ranks are the fold's: ``apply`` ranks the photo together for a geometry claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients import photo_path, photo_path_errors
from src.config.env import EnvError
from src.config.project_context import current_project_id, current_project_key
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.session import async_session_factory
from src.domain import claim_builders, derived_keys
from src.domain.claim_builders_region import set_geometry
from src.domain.claim_kinds import KINDS, ClaimKind, Layer
from src.domain.item_geometry import ItemBoxError, validate_item_box
from src.domain.region_boxes import RegionBox
from src.schemas.curation.config_common import error_body
from src.services.curation.edit_history import GEOMETRY_UNDO_WRITER, GEOMETRY_WRITER
from src.services.curation.image_detail import written_image
from src.services.curation.item_embed_inline import EmbedOutcome, embed_item_inline
from src.services.curation.label_undo import CropNotFoundError, item_by_id, newest_operation_with
from src.services.record.human import Act, run_one


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claim_payloads import Box4
    from src.schemas.curation.images import BoxView, ImageCounts
    from src.services.record.human import Builder, Seen

logger = get_logger(__name__)

#: A region box counts as inside the item box up to this slack.
INSIDE_TOLERANCE = 1e-4

UNDO_KINDS = frozenset({ClaimKind.GEOMETRY_SET})
"""What a geometry undo steps back over: a drawn item is not a move to undo."""
BOX_LAYERS = (Layer.BOX, Layer.REGION)


class GeometryConflictError(Exception):
    """The caller's revision is not the stored one."""


class RegionsOutsideItemError(Exception):
    """Region boxes would fall outside the new item box and were not listed to be dropped."""

    def __init__(self, box_ids: list[str]) -> None:
        super().__init__('regions_outside_item')
        self.box_ids = box_ids


class RegionsChangedError(Exception):
    """The edit to undo dropped region boxes and a box or region claim has been written since."""


class NoGeometryToUndoError(Exception):
    """The item has no live geometry edit on record."""


@dataclass(frozen=True)
class GeometryResult:
    item: dict[str, Any]
    """The stored item as the record serves it now."""
    boxes: list[BoxView]
    """Every box of the item's image, as an annotation write answers."""
    counts: ImageCounts
    embed: EmbedOutcome


def _inside(inner: Sequence[float], outer: Sequence[float]) -> bool:
    slack = INSIDE_TOLERANCE
    return (
        inner[0] >= outer[0] - slack
        and inner[1] >= outer[1] - slack
        and inner[2] <= outer[2] + slack
        and inner[3] <= outer[3] + slack
    )


def checked_box(bbox: Sequence[float]) -> Box4:
    """``bbox`` validated, or the 422 the API answers (``box_out_of_image``, ``degenerate_box``,
    ``box_too_small`` with ``min_side``)."""
    try:
        return validate_item_box(bbox)
    except ItemBoxError as exc:
        raise RequestRejectedError(422, error_body(exc.code, exc.message, **exc.fields)) from exc  # type: ignore[arg-type]


def edit_builder(
    bbox: Box4, *, expected_revision: int, drop_region_box_ids: Sequence[str], op_id: str
) -> Builder:
    """The act of a box edit. Raises :class:`GeometryConflictError` on a stale revision and
    :class:`RegionsOutsideItemError` when region boxes would be left outside the new box."""
    drop = set(drop_region_box_ids)

    def build(seen: Seen) -> Act:
        state = seen.state
        if state.geometry_revision != expected_revision:
            raise GeometryConflictError
        outside = [b for b in seen.fold.boxes if not _inside(b.bbox, bbox)]
        unlisted = sorted(b.box_id for b in outside if b.box_id not in drop)
        if unlisted:
            raise RegionsOutsideItemError(unlisted)
        dropped = [RegionBox(b.box_id, b.bbox, b.state) for b in outside if b.box_id in drop]
        return Act(
            claims=set_geometry(
                seen.view, bbox, drop=dropped, region_seq=state.region_seen_seq, op_id=op_id
            )
        )

    return build


def undo_builder(*, expected_revision: int, op_id: str) -> Builder:
    """The act of a geometry undo: withdraw the newest operation with a live geometry claim."""

    def build(seen: Seen) -> Act:
        if seen.state.geometry_revision != expected_revision:
            raise GeometryConflictError
        newest = newest_operation_with(seen.inputs.claims, UNDO_KINDS)
        if newest is None:
            raise NoGeometryToUndoError
        _op, held = newest
        newest_id = max(c.claim_id for c in held)
        dropped_boxes = any(c.kind is ClaimKind.BOX_DELETED for c in held)
        if dropped_boxes and any(
            c.claim_id > newest_id and KINDS[c.kind].layer in BOX_LAYERS
            for c in seen.inputs.claims
            if c.kind is not ClaimKind.WITHDRAW
        ):
            raise RegionsChangedError
        chosen = claim_builders.LiveOperation(_op, '', tuple(c.claim_id for c in held))
        return Act(claims=claim_builders.withdraw_operation(seen.view, chosen, op_id=op_id))

    return build


def _not_found(crop_id: str) -> RequestRejectedError:
    return RequestRejectedError(
        404, error_body('crop_not_found', f'crop not found: {crop_id}', crop_ids=[crop_id])
    )


async def _conflict(crop_id: str) -> RequestRejectedError:
    item = await item_by_id(crop_id)
    return RequestRejectedError(
        409,
        error_body(
            'geometry_conflict',
            'the box was changed by someone else; reload the item and try again',
            current_geometry_revision=int(item['geometry_revision'] or 0),
            item=item,
        ),
    )


async def _forget_old_crop(
    image_id: str, old_box: Sequence[float], new_box: Sequence[float]
) -> None:
    """Erase every crop file (plain, padded, sized) of the box the item left. The files are named by
    their box, so a stale one is never served for the new box; a failed erase is logged and the
    edit stands."""
    try:
        wire_id = derived_keys.check_image_id(image_id)
        old_id = derived_keys.box_id(old_box)
        if old_id == derived_keys.box_id(new_box):
            return
    except ValueError:
        return
    try:
        front = photo_path.get_photo_path_client()
        await front.forget_derived(current_project_key(), boxes={wire_id: [old_id]})
    except (
        photo_path_errors.PhotoPathCallError,
        photo_path_errors.PhotoPathUnavailableError,
        EnvError,
    ) as exc:
        logger.warning('forget_derived_failed', image_id=wire_id, error=str(exc))


async def _write(
    crop_id: str, *, undo: bool, build_for: Any, params: dict[str, Any]
) -> GeometryResult:
    project = current_project_id()
    try:
        before = await item_by_id(crop_id)
    except CropNotFoundError as exc:
        raise _not_found(crop_id) from exc
    try:
        written = await run_one(
            project,
            crop_id,
            kind='undo' if undo else 'geometry',
            created_by=GEOMETRY_UNDO_WRITER if undo else GEOMETRY_WRITER,
            params=params,
            build_for=build_for,
            ranked=True,
        )
    except GeometryConflictError as exc:
        raise await _conflict(crop_id) from exc
    except RegionsOutsideItemError as exc:
        raise RequestRejectedError(
            422,
            error_body(
                'regions_outside_item',
                'region boxes would fall outside the item box; list them in drop_region_box_ids',
                box_ids=exc.box_ids,
            ),
        ) from exc
    except RegionsChangedError as exc:
        raise RequestRejectedError(
            409,
            error_body(
                'regions_changed',
                'the region boxes were edited after this move dropped some; undo it by hand',
            ),
        ) from exc
    except NoGeometryToUndoError as exc:
        raise RequestRejectedError(
            409, error_body('nothing_to_undo', f'nothing to undo for crop geometry {crop_id}')
        ) from exc
    if written.status != 'written':
        raise _not_found(crop_id)
    item = await item_by_id(crop_id)
    image_id = str(item['image_id'])
    await _forget_old_crop(image_id, before['bbox_norm'], item['bbox_norm'])
    async with async_session_factory()() as session:
        boxes, counts = await written_image(session, project, image_id)
    return GeometryResult(item, boxes, counts, await embed_item_inline(crop_id))


async def edit_geometry(
    crop_id: str,
    *,
    bbox: Sequence[float],
    expected_revision: int,
    drop_region_box_ids: Sequence[str],
) -> GeometryResult:
    """Move or resize ``crop_id``'s box. Raises :class:`~src.core.exceptions.RequestRejectedError`:
    404, 409 ``geometry_conflict`` (carrying the current item), 422 ``regions_outside_item`` or a
    refused box."""
    box = checked_box(bbox)

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return edit_builder(
            box,
            expected_revision=expected_revision,
            drop_region_box_ids=drop_region_box_ids,
            op_id=op_id,
        )

    return await _write(
        crop_id,
        undo=False,
        build_for=build_for,
        params={'selected': 1, 'dropped': len(drop_region_box_ids)},
    )


async def undo_geometry(crop_id: str, *, expected_revision: int) -> GeometryResult:
    """Put back the geometry before the newest edit that is still live, if the item is still at
    ``expected_revision``. Raises a 404, 409 ``geometry_conflict``, ``nothing_to_undo`` or
    ``regions_changed`` :class:`~src.core.exceptions.RequestRejectedError`."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return undo_builder(expected_revision=expected_revision, op_id=op_id)

    return await _write(crop_id, undo=True, build_for=build_for, params={'selected': 1})
