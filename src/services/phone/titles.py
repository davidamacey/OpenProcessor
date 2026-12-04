"""Title drafts a phone writes for the library's memories (chapter 17 INTERFACE section 7).

The server tells a phone, for the memories that want one, the facts the memory's template title is filled
from, as words (:func:`facts_of`): never a picture, never a face, never a name the person did not give. The
phone's small language model writes one line; the server keeps it as ``offered`` only while the memory is
still at the revision the facts were read at. A draft is a suggestion: it becomes the title only when the
person uses it, through the one title edit (:func:`~src.services.library.memories.edits.patch_memory`, a
person's edit that undo takes back). ``OP_PHONE_TITLE_DRAFTS`` off refuses every route here.
"""

from __future__ import annotations

import calendar
import uuid
from typing import TYPE_CHECKING

from src.config import phone as settings
from src.db.repos import library_memory_views as views, phone_hints as repo
from src.db.session import async_session_factory, project_tx
from src.domain import phone_words
from src.schemas.curation.library_create import MemoryPatch
from src.schemas.curation.phone_titles import (
    MAX_TITLE_REQUESTS,
    TitleDraftAnswer,
    TitleDraftBatch,
    TitleDraftRefusal,
    TitleFacts,
    TitleRequest,
    TitleRequests,
)
from src.services.curation.list_cursor import decode_cursor, encode_cursor
from src.services.library.memories import detail, edits
from src.services.phone import acks
from src.services.rejections import rejection


if TYPE_CHECKING:
    import datetime as dt

    from src.schemas.curation.library_create import Memory

SORT_ID = 'title_requests'


def _off() -> Exception:
    return rejection(409, 'title_drafts_off', phone_words.FEATURE_REFUSAL_WORDS['title_drafts_off'])


def _changed() -> Exception:
    return rejection(
        409, 'title_facts_changed', phone_words.FEATURE_REFUSAL_WORDS['title_facts_changed']
    )


def _require_on() -> None:
    if not settings.title_drafts_enabled():
        raise _off()


def period_words(start: dt.date, end: dt.date) -> str:
    """The period as served words: ``June 2026``, ``June to August 2026`` or ``June 2025 to January 2026``."""
    first, last = calendar.month_name[start.month], calendar.month_name[end.month]
    if (start.year, start.month) == (end.year, end.month):
        return f'{first} {start.year}'
    if start.year == end.year:
        return f'{first} to {last} {start.year}'
    return f'{first} {start.year} to {last} {end.year}'


def facts_of(memory: repo.WantingMemory) -> TitleFacts:
    """The facts of one memory: its kind, period and length. Places, named people and event words are not
    read yet (no set statement serves them for a page of memories), so they are empty."""
    return TitleFacts.model_validate(
        {
            'kind': memory.kind,
            'period': period_words(memory.period_start, memory.period_end),
            'days': (memory.period_end - memory.period_start).days + 1,
            'places': [],
            'people': [],
            'season': None,
            'events': [],
        }
    )


async def requests(
    project: uuid.UUID, device_id: str, cursor: str | None, credential: uuid.UUID | None
) -> TitleRequests:
    """One page of the memories that want a draft from this phone, after ``cursor`` (a memory key).

    Raises:
        RequestRejectedError: 409 ``title_drafts_off``; 404 ``device_not_found``.
        CursorError: a cursor this list did not serve.
    """
    _require_on()
    after = 0 if cursor is None else int(decode_cursor(cursor, sort_id=SORT_ID)[0])
    async with async_session_factory()() as session, project_tx(session, project):
        await acks.device_key(session, project, device_id, credential)
        found = await repo.memories_wanting_drafts(session, project, after, MAX_TITLE_REQUESTS + 1)
    page = found[:MAX_TITLE_REQUESTS]
    return TitleRequests(
        items=[
            TitleRequest(memory_id=str(m.entity_id), facts_revision=m.revision, facts=facts_of(m))
            for m in page
        ],
        next_cursor=(
            encode_cursor(SORT_ID, [page[-1].entity_key]) if len(found) > len(page) else None
        ),
    )


def _uuid(memory_id: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(memory_id)
    except ValueError:
        return None


async def store(
    project: uuid.UUID, body: TitleDraftBatch, credential: uuid.UUID | None
) -> TitleDraftAnswer:
    """Keep each draft whose memory is still at the revision the phone read; refuse the rest.

    Raises:
        RequestRejectedError: 409 ``title_drafts_off``; 404 ``device_not_found``.
    """
    _require_on()
    rows = {
        wanted: {'memory_id': str(wanted), 'draft': i.draft, 'revision': i.facts_revision}
        for i in body.items
        if (wanted := _uuid(i.memory_id)) is not None
    }
    async with async_session_factory()() as session, project_tx(session, project):
        device = await acks.device_key(session, project, body.device_id, credential)
        kept = await repo.store_drafts(session, project, device, list(rows.values()))
    refused = [
        TitleDraftRefusal(
            memory_id=i.memory_id,
            code='title_facts_changed',
            sentence=phone_words.FEATURE_REFUSAL_WORDS['title_facts_changed'],
        )
        for i in body.items
        if (_uuid(i.memory_id) or uuid.UUID(int=0)) not in kept
    ]
    return TitleDraftAnswer(stored=len(body.items) - len(refused), refused=refused)


async def _offered(project: uuid.UUID, memory_id: str) -> tuple[views.MemoryRow, repo.Draft]:
    wanted = _uuid(memory_id)
    async with async_session_factory()() as session, project_tx(session, project):
        row = None if wanted is None else await views.memory_row(session, project, wanted)
        if row is None:
            raise detail.not_found(memory_id)
        found = await repo.draft_of(session, row.entity_key)
    if found is None or found.state != 'offered':
        raise rejection(404, 'not_found', f'memory {memory_id} has no title draft on offer')
    return row, found


async def use(project: uuid.UUID, memory_id: str) -> Memory:
    """Make the draft the memory's title, as the person's own edit (one ``memory_edit`` that undo takes
    back), then mark it ``used``.

    Raises:
        RequestRejectedError: 404 ``not_found`` (no memory, or no offered draft); 409 ``title_facts_changed``
            when the memory changed since the phone read it.
        RevisionConflictError: the memory changed while the title was applied (409).
    """
    row, found = await _offered(project, memory_id)
    if found.facts_revision != row.revision:
        raise _changed()
    await edits.patch_memory(
        project, memory_id, MemoryPatch(title=found.draft, expected_revision=row.revision)
    )
    return await _mark(project, memory_id, row.entity_key, 'used')


async def dismiss(project: uuid.UUID, memory_id: str) -> Memory:
    """Turn the offered draft down; the memory's title is not touched.

    Raises:
        RequestRejectedError: 404 ``not_found`` (no memory, or no offered draft)."""
    row, _found = await _offered(project, memory_id)
    return await _mark(project, memory_id, row.entity_key, 'dismissed')


async def _mark(project: uuid.UUID, memory_id: str, key: int, state: str) -> Memory:
    async with async_session_factory()() as session, project_tx(session, project):
        await repo.set_draft_state(session, key, state)
    async with async_session_factory()() as session:
        return await detail.get_memory(session, project, memory_id)
