"""A person draws a box on an image: the box becomes an item.

The item's id is made from the request id (:func:`~src.domain.item_geometry.drawn_crop_id`), so a
retry of the same request meets the item that exists and is answered from it (no table, no lock:
``items`` has a unique ``(project, crop_id)`` and the photo lock serialises the two racers). One
transaction writes the operation's row, the item's identity row and three claims (``item_drawn``, the
person's class and, when the image's other items are held out, the same freeze), then folds the whole
photo, because a new item changes the ranks.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.db.repos.claims import load_claims_for_items
from src.db.repos.items import NewItem, insert_items, item_keys_by_crop_id, item_keys_of_photos
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photos import load_photos, photo_keys_by_image_id
from src.db.repos.records import save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import ItemView
from src.domain.claim_builders_region import draw_object
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import split_claims
from src.domain.claim_payloads import HoldoutFrozen
from src.domain.item_geometry import drawn_crop_id
from src.domain.region_boxes import box4
from src.schemas.curation.config_common import error_body
from src.services.classes.resolve import class_id_for_name, class_name_for_id
from src.services.curation.edit_history import GEOMETRY_WRITER
from src.services.curation.image_detail import written_image
from src.services.curation.item_embed_inline import EmbedOutcome, embed_item_inline
from src.services.curation.item_geometry import checked_box
from src.services.curation.label_undo import item_by_id
from src.services.near_duplicates.pending import enqueue_pending
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.services.record.human import open_operation
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.images import BoxView, ImageCounts


@dataclass(frozen=True)
class DrawnItem:
    item: dict[str, Any]
    """The stored item as the record serves it."""
    created: bool
    boxes: list[BoxView]
    counts: ImageCounts
    embed: EmbedOutcome


def _refuse(status: int, code: Any, message: str, **fields: Any) -> RequestRejectedError:
    return RequestRejectedError(status, error_body(code, message, **fields))


async def _active_class(class_name: str) -> tuple[int, str]:
    class_id = await class_id_for_name(class_name)
    name = None if class_id is None else await class_name_for_id(class_id)
    if class_id is None or name is None:
        raise _refuse(
            422,
            'unknown_class',
            f'there is no active class called "{class_name}"',
            class_name=class_name,
        )
    return class_id, name


def _repeat(stored: dict[str, Any], box: Sequence[float], class_name: str) -> dict[str, Any]:
    """``stored`` when it is what this request asks for; 409 ``request_id_reused`` (with the
    stored item) when the same request id came with another box or class. The stored item is
    compared as it is now: a retry after a person edited it is told so rather than answered
    with a box the editor did not ask for."""
    same_box = (
        len(stored.get('bbox_norm') or []) == 4
        and max(abs(a - b) for a, b in zip(stored['bbox_norm'], box, strict=True)) < 1e-9
    )
    same_class = str(stored.get('class_name') or '').casefold() == class_name.strip().casefold()
    if same_box and same_class:
        return stored
    raise _refuse(
        409,
        'request_id_reused',
        'this request_id already created an item with another box or class; use a new request_id',
        item=stored,
    )


async def _answer(item: dict[str, Any], *, created: bool) -> DrawnItem:
    async with async_session_factory()() as session:
        boxes, counts = await written_image(session, current_project_id(), str(item['image_id']))
    return DrawnItem(item, created, boxes, counts, await embed_item_inline(str(item['crop_id'])))


async def _stored_item(crop_id: str) -> dict[str, Any] | None:
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        exists = await item_keys_by_crop_id(session, current_project_id(), [crop_id])
    return await item_by_id(crop_id) if exists else None


async def _freeze_id(session: AsyncSession, photo_key: int) -> str | None:
    """The freeze the image's items are held out by (D-11): a new item there is held out too."""
    siblings = await item_keys_of_photos(session, [photo_key])
    claims = await load_claims_for_items(session, siblings)
    for item_claims in claims.values():
        for claim in split_claims(item_claims).live:
            if claim.kind is ClaimKind.HOLDOUT_FROZEN:
                assert isinstance(claim.payload, HoldoutFrozen)
                return claim.payload.freeze_id
    return None


class _AlreadyDrawnError(Exception):
    """A parallel request with the same id created the item first; the operation row opened for
    this one rolls back with the transaction."""


async def _draw(
    image_id: str, box: Sequence[float], class_id: int, class_name: str, request_id: uuid.UUID
) -> None:
    """Write the item and its claims in one transaction. Raises :class:`_AlreadyDrawnError`."""
    project = current_project_id()
    crop_id = drawn_crop_id(image_id, request_id)
    async with async_session_factory()() as session, project_tx(session, project):
        photos = await photo_keys_by_image_id(session, project, [image_id])
        if image_id not in photos:
            raise _refuse(404, 'image_not_found', f'image not found: {image_id}')
        photo_key = photos[image_id]
        [photo] = await load_photos(session, project, [photo_key])
        op_id = await open_operation(
            session,
            project,
            kind='draw',
            created_by=GEOMETRY_WRITER,
            params={'selected': 1, 'image_id': image_id, 'class_name': class_name},
        )
        await lock_photos(session, [photo_key])
        stored = await insert_items(session, project, [NewItem(photo_key, crop_id)])
        if crop_id not in stored:
            raise _AlreadyDrawnError
        freeze = await _freeze_id(session, photo_key)
        view = ItemView(crop_id=crop_id, photo_key=photo_key, frame=photo.frame, bbox=box4(box))
        await apply(
            session,
            project,
            claims=draw_object(
                view,
                class_name=class_name,
                class_id_hint=class_id,
                request_id=str(request_id),
                freeze=None if freeze is None else (freeze, None),
                op_id=str(op_id),
            ),
            item_keys=[stored[crop_id]],
            context=await fold_context(session, project),
            photo_scope=True,
        )
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={'selected': 1, 'count': 1, 'finished_at': now_iso()},
        )
        await enqueue_pending(session, project, 'item', [crop_id], 'added')


async def create_drawn_item(
    *, image_id: str, bbox: Sequence[float], class_name: str, request_id: uuid.UUID
) -> DrawnItem:
    """Create the item, or return the one this ``request_id`` already created.

    A repeat is answered from the stored item before the class and image are checked again, so a
    retry still succeeds after the class was deprecated; with another box or class it is 409
    ``request_id_reused``. Raises :class:`~src.core.exceptions.RequestRejectedError`: 422 for a
    refused box or ``unknown_class``, 404 ``image_not_found``, 409 ``request_id_reused``."""
    box = checked_box(bbox)
    crop_id = drawn_crop_id(image_id, request_id)
    if (repeat := await _stored_item(crop_id)) is not None:
        return await _answer(_repeat(repeat, box, class_name), created=False)
    class_id, canonical = await _active_class(class_name)
    try:
        await _draw(image_id, box, class_id, canonical, request_id)
    except _AlreadyDrawnError:
        raced = await _stored_item(crop_id)
        return await _answer(_repeat(raced or {}, box, class_name), created=False)
    return await _answer(await item_by_id(crop_id), created=True)
