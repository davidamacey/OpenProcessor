"""The reader and writer of ``photo_machine_captions``: the short caption a vision model wrote for a photo.

One row per photo, written only by the ``library_captions`` job (:mod:`src.services.library.captions`) and never into
``photo_state.caption``, which is the person's own text. Every function takes a session already inside ``project_tx``
and never commits. Each statement is a constant or a function of a model, so the plan test reads the text the code sends
(``tests/db/test_photo_machine_captions_plans.py``):

* :func:`caption_of`: ``pk_photo_machine_captions``, one probe;
* :func:`still_eligible` (the page's conditions again for the photos a run is about to write): ``ix_photos_project_photo`` or
  ``pk_photos``, ``pk_photo_state`` and ``pk_photo_machine_captions``, once per key;
* :func:`uncaptioned_page` (the next photos with no caption, in key order): ``ix_photos_project_photo`` for the range and
  the order, then ``pk_photo_state`` and ``pk_photo_machine_captions`` once per photo of the page;
* :func:`captioned_page` (the next captions, in key order): ``pk_photo_machine_captions``;
* :func:`upsert_captions`: one multi-row ``INSERT ... ON CONFLICT`` for the whole batch.

Paging is by key (``photo_key > :after``), never ``OFFSET`` (https://www.postgresql.org/docs/18/queries-limit.html).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, bindparam, select, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.models.photos import PhotoMachineCaption
from src.db.repos.upserts import upsert_distinct
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class MachineCaption:
    """One caption to store: the photo, the model's text and the label of the model."""

    photo_key: int
    text: str
    model_label: str


_ELIGIBLE = (
    'FROM photos p JOIN photo_state s ON s.photo_key = p.photo_key '
    "WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.source_state = 'present' "
    'AND NOT s.hidden AND NOT s.locked AND s.trashed_at IS NULL '
    'AND NOT EXISTS (SELECT 1 FROM photo_machine_captions c '
    'WHERE c.project_id = p.project_id AND c.photo_key = p.photo_key)'
)
UNCAPTIONED_PAGE = text(
    f'SELECT p.photo_key, p.image_id {_ELIGIBLE} AND p.photo_key > :after '  # nosec B608  constant fragments
    'ORDER BY p.photo_key LIMIT :limit'
).bindparams(bindparam('after', type_=BigInteger()))
ELIGIBLE_NOW = text(
    f'SELECT p.photo_key {_ELIGIBLE} AND p.photo_key = ANY(:keys)'  # nosec B608  constant fragments
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
"""The next photos the job may caption: a present still that is not hidden, locked or in the trash, with no caption yet.
A hide rule of the library (a person, a place, a date range) leaves a photo out on top of this, which
:func:`~src.services.library.exclusion_filters.visible_photo_keys` decides from the page this returns."""


async def uncaptioned_page(
    session: AsyncSession, project_id: uuid.UUID, after: int, limit: int
) -> list[tuple[int, str]]:
    """Up to ``limit`` ``(photo_key, image_id)`` above ``after`` that the job may caption, in key order (the wire id
    is the one the preview is asked for)."""
    rows = await session.execute(
        UNCAPTIONED_PAGE, {'project': project_id, 'after': after, 'limit': limit}
    )
    return [(int(r.photo_key), to_wire(r.image_id)) for r in rows]


async def still_eligible(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` the job may still caption (the page's own conditions again, so a photo hidden, locked,
    trashed or captioned while the model answered is not written)."""
    if not photo_keys:
        return []
    rows = await session.execute(
        ELIGIBLE_NOW, {'project': project_id, 'keys': sorted(set(photo_keys))}
    )
    return [int(r.photo_key) for r in rows]


async def captioned_page(
    session: AsyncSession, project_id: uuid.UUID, after: int, limit: int
) -> list[int]:
    """Up to ``limit`` keys above ``after`` of photos that hold a caption, in key order (the walk that makes the
    search documents agree with the ``machine_captions`` switch)."""
    stmt = (
        select(PhotoMachineCaption.photo_key)
        .where(PhotoMachineCaption.project_id == project_id, PhotoMachineCaption.photo_key > after)
        .order_by(PhotoMachineCaption.photo_key)
        .limit(limit)
    )
    return [int(k) for k in (await session.execute(stmt)).scalars()]


async def caption_of(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> tuple[str, str] | None:
    """``(text, model_label)`` of the photo's machine caption, or ``None`` when it has none."""
    stmt = select(PhotoMachineCaption.text, PhotoMachineCaption.model_label).where(
        PhotoMachineCaption.project_id == project_id, PhotoMachineCaption.photo_key == photo_key
    )
    row = (await session.execute(stmt)).one_or_none()
    return None if row is None else (row.text, row.model_label)


async def upsert_captions(
    session: AsyncSession, project_id: uuid.UUID, captions: Sequence[MachineCaption]
) -> None:
    """Store the captions, one statement for the batch; a photo that has one gets the new text and time."""
    if not captions:
        return
    now = dt.datetime.now(dt.UTC)
    rows = [
        {
            'project_id': project_id,
            'photo_key': c.photo_key,
            'text': c.text,
            'model_label': c.model_label,
            'made_at': now,
        }
        for c in captions
    ]
    await upsert_distinct(
        session, PhotoMachineCaption, rows, key=('project_id', 'photo_key'), no_compare=('made_at',)
    )
