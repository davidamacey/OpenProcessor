"""A person's note on an event, trip or memory: the one writer.

A note is a claim (``entity_note_set``) over the entity, so a rebuild or a refresh of the entity keeps
it, the library's undo takes it back and the erasure of the collection takes it with it. It is folded
into ``entity_state.note``, which only the folded record writes. The operation that carries it
(``entity_note``) keeps the collection's wire id and whether the note was set or cleared, never the
text: an operation row is listed to the person and kept for undo, and the text must stay in the claim.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import entity_words as words
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_library_advanced import NOTE_ENTITY_KINDS, entity_note_set
from src.domain.claim_payloads import NOTE_MAX_CHARS
from src.domain.wire_ids import parse_dashed
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft

OPERATION = 'entity_note'
FAMILIES: dict[str, tuple[str, ...]] = {'event': ('event', 'trip'), 'memory': ('memory',)}
"""The kinds of entity each route family takes: the events route serves events and trips."""


def _not_found(wire_id: str) -> Exception:
    return rejection(404, 'not_found', f'no event, trip or memory {wire_id} in this library')


def clean_note(note: str | None) -> str | None:
    """The note as it is stored: trimmed, ``None`` for an empty one (which clears).

    Raises:
        RequestRejectedError: 422 ``validation_failed`` for a note longer than the limit.
    """
    text = None if note is None else note.strip()
    if not text:
        return None
    if len(text) > NOTE_MAX_CHARS:
        msg = f'a note is at most {NOTE_MAX_CHARS:,} characters; this one has {len(text):,}'
        raise rejection(422, 'validation_failed', msg)
    return text


def marker(note: str | None) -> dict[str, str]:
    """What an operation's ``params`` say about a note: that it was set or cleared, not what it says."""
    return {'note': 'cleared' if clean_note(note) is None else 'set'}


def note_claim(entity_key: int, entity_kind: str, note: str | None, op_id: str) -> ClaimDraft:
    """The claim of ``note`` (cleaned) on the entity; ``None`` or blank clears it."""
    return entity_note_set(entity_key, entity_kind=entity_kind, note=clean_note(note), op_id=op_id)


async def set_note(
    project: uuid.UUID, kind: str, wire_id: str, note: str | None, expected_revision: int
) -> None:
    """Set, change or clear the note of the event, trip or memory ``wire_id`` as one operation
    ``entity_note``. ``kind`` is the route's family: ``event`` (an event or a trip) or ``memory``.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an id that is not an entity of that family; 422
            ``validation_failed`` for an entity that takes no note (a person, an album, a place) or a
            note over the limit.
        RevisionConflictError: ``expected_revision`` is not the entity's (409).
    """
    text = clean_note(note)
    wanted = parse_dashed(wire_id)
    if wanted is None:
        raise _not_found(wire_id)
    async with async_session_factory()() as session, project_tx(session, project):
        target = await words.note_target(session, project, wanted)
    if target is None:
        raise _not_found(wire_id)
    if target.kind not in NOTE_ENTITY_KINDS:
        msg = 'a note goes on an event, a trip or a memory'
        raise rejection(422, 'validation_failed', msg)
    if target.kind not in FAMILIES[kind]:
        raise _not_found(wire_id)

    async def make(_session: Any, op_id: str) -> human.GalleryBuilder:
        return lambda _seen: [note_claim(target.entity_key, target.kind, text, op_id)]

    done = await human.run_gallery_one(
        project,
        kind=OPERATION,
        params={'collection': wire_id, **marker(text)},
        subjects=human.GallerySubjects(entity_keys=(target.entity_key,)),
        build_for=make,
        expected_revision=expected_revision,
    )
    if done.status == 'missing':
        raise _not_found(wire_id)
