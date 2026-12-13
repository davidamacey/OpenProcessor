"""The one function every send of a picture calls: is there a burned copy, and is it ready (plan 15 section 4.10).

:func:`copy_for` answers for one photo and one kind of send, in this order (fail closed: no path sends the original or
an unburned rendition while a redaction applies):

1. every style is ``show``: the caller sends as today (:class:`Unredacted`);
2. the analysis that finds the boxes has not settled: :class:`Pending` ``waiting_for_analysis``, **before** the boxes
   are looked at, because an unsettled photo may simply have no boxes yet; no copy is started;
3. no box of a styled subject: the caller sends as today;
4. the copy of this key (:mod:`src.db.repos.outbound_copies`, Q14): ready is :class:`Ready` (``used_at`` moved at most
   once an hour); missing is inserted ``pending`` and the job ``privacy_redact`` is started, in the caller's
   transaction through an outbox, so a second caller joins it; pending is :class:`Pending`; failed is :class:`Failed`.
   A copy that has been pending or failed for more than :data:`~src.domain.redaction.RETRY_AFTER_S` is started again
   (a job that died without ending its row must not leave the key stuck).

The key is the photo, the privacy-setting revision, the styles, the box revision (:func:`src.domain.redaction.box_digest`)
and the recipe; a change of any of them is a new key and an old copy is never served again.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config.plate_text import effective_mode
from src.db.repos import outbound_copies as copies, privacy_policies
from src.db.session import async_session_factory, project_tx
from src.domain.privacy_display import PrivacyValues
from src.domain.redaction import (
    PENDING_ANALYSIS,
    PENDING_RENDER,
    REDACTION_VERSION,
    RETRY_AFTER_S,
    Covered,
    Send,
    Styles,
    box_digest,
    styles,
)
from src.domain.wire_ids import to_wire
from src.services.jobs.service import Outbox, start_job
from src.services.library import settings
from src.services.library.people.face_switch import faces_on
from src.services.privacy.redact_boxes import redact_for_photos


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import PhotoSource
    from src.schemas.curation.privacy_display import RedactBox

JOB_KIND: Final = 'privacy_redact'
REQUESTER: Final = 'outbound'
PICTURES: Final = 'pictures'


@dataclass(frozen=True)
class Unredacted:
    """No redaction applies: send as today."""


@dataclass(frozen=True)
class Pending:
    """No copy can be sent yet (``reason`` is ``waiting_for_analysis`` or ``rendering``)."""

    reason: str


@dataclass(frozen=True)
class Failed:
    """The copy could not be made (``reason`` is one of :data:`~src.domain.redaction.FAILURES`)."""

    reason: str


@dataclass(frozen=True)
class Ready:
    """The copy is made: its files are under ``copy_id``."""

    copy_id: uuid.UUID


Copy = Unredacted | Pending | Failed | Ready
UNREDACTED: Final = Unredacted()


def content_id(photo: PhotoSource) -> str:
    """What says the photo's pixels are the same file: its SHA-256, else the hash and size the scan keeps for a photo
    not hashed yet (a file edited in place changes either)."""
    return photo.content_sha256 or f'{photo.imohash}:{photo.size_bytes}'


def covered(boxes: tuple[RedactBox, ...]) -> list[Covered]:
    return [Covered(b.kind, b.style, (b.box[0], b.box[1], b.box[2], b.box[3])) for b in boxes]


async def send_styles(session: AsyncSession, project: uuid.UUID, sends: Send) -> tuple[Styles, int]:
    """The styles of ``sends`` for the project and the revision of the privacy row they were read at (0 with no
    row). A subject of a switched-off feature stays ``show`` (inside ``project_tx``)."""
    row = await privacy_policies.read_policy(session, project)
    actions = PrivacyValues() if row is None else row.actions
    revision = 0 if row is None else row.revision
    wanted = styles(actions, sends)
    if wanted.is_show:
        return wanted, revision
    library = await settings.read_values(session, project)
    plates_on = effective_mode(None if row is None else row.plate_mode) != 'off'
    return wanted.only(faces_on=faces_on(library), plates_on=plates_on), revision


async def _start(
    session: AsyncSession,
    project: uuid.UUID,
    row: copies.CopyRow,
    outbox: Outbox,
    attempt: int | None,
) -> None:
    suffix = '' if attempt is None else f':{attempt}'
    await start_job(
        session,
        JOB_KIND,
        project,
        params={'copy_keys': [row.copy_key]},
        idempotency_key=f'outbound:{to_wire(row.copy_id)}{suffix}',
        requested_by=REQUESTER,
        outbox=outbox,
    )


async def copy_for(
    session: AsyncSession,
    project: uuid.UUID,
    photo: PhotoSource,
    sends: Send,
    outbox: Outbox,
) -> Copy:
    """The copy ``sends`` may use for ``photo`` (inside the caller's ``project_tx``; the caller sends ``outbox`` after
    the commit)."""
    wanted, revision = await send_styles(session, project, sends)
    if wanted.is_show:
        return UNREDACTED
    found = (await redact_for_photos(session, project, [photo.photo_key], wanted.by_kind()))[
        photo.photo_key
    ]
    if found.pending:
        return Pending(PENDING_ANALYSIS)
    if not found.boxes:
        return UNREDACTED
    row, created = await copies.get_or_create(
        session,
        project,
        photo_key=photo.photo_key,
        part=PICTURES,
        privacy_revision=revision,
        styles=wanted.text,
        box_digest=box_digest(
            content_id(photo), wanted.text, REDACTION_VERSION, covered(found.boxes)
        ),
        recipe=REDACTION_VERSION,
    )
    if row.state == 'ready':
        await copies.touch_used(session, project, row.copy_key)
        return Ready(row.copy_id)
    if created:
        await _start(session, project, row, outbox, None)
        return Pending(PENDING_RENDER)
    attempt = await copies.restart(session, project, row.copy_key, after_s=RETRY_AFTER_S)
    if attempt is not None:
        await _start(session, project, row, outbox, attempt)
        return Pending(PENDING_RENDER)
    if row.state == 'failed' and row.reason is not None:
        return Failed(row.reason)
    return Pending(PENDING_RENDER)


async def resolve(project: uuid.UUID, photo: PhotoSource, sends: Send) -> Copy:
    """:func:`copy_for` in a transaction of its own, with the job it started sent after the commit."""
    outbox = Outbox()
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            copy = await copy_for(session, project, photo, sends, outbox)
        await outbox.send(session, project)
    return copy
