"""Title drafts a phone writes for the library's memories (chapter 17 INTERFACE section 7).

The server tells a phone, for the memories that want one, the facts the memory's template title is filled
from, as words (:mod:`~src.services.phone.title_facts`): never a picture, never a face, never a name the person did not give. The
phone's small language model writes one line; the server keeps it as ``offered`` only while the memory is
still at the revision the facts were read at. A draft is a suggestion: it becomes the title only when the
person uses it, through the one title edit (:func:`~src.services.library.memories.edits.patch_memory`, a
person's edit that undo takes back). The server setting ``phones.title_drafts`` off (it is on by default) refuses every route here.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import (
    library_memory_views as views,
    phone_hints as repo,
    settings as settings_repo,
)
from src.db.session import async_session_factory, project_tx
from src.domain import phone_words
from src.domain.location_policy import facts_token, facts_token_revision
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_create import MemoryPatch
from src.schemas.curation.phone_titles import (
    MAX_TITLE_REQUESTS,
    TitleDraftAnswer,
    TitleDraftBatch,
    TitleDraftRefusal,
    TitleRequest,
    TitleRequests,
)
from src.services.curation.list_cursor import decode_cursor, encode_cursor
from src.services.library.memories import detail, edits
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.served_row import served_row
from src.services.phone import acks, title_facts
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
    from src.schemas.curation.library_create import Memory

SORT_ID = 'title_requests'


def _off() -> Exception:
    return rejection(409, 'title_drafts_off', phone_words.FEATURE_REFUSAL_WORDS['title_drafts_off'])


def _changed() -> Exception:
    return rejection(
        409, 'title_facts_changed', phone_words.FEATURE_REFUSAL_WORDS['title_facts_changed']
    )


def _require_on(phones: PhoneSection) -> None:
    if not phones.title_drafts:
        raise _off()


async def requests(
    project: uuid.UUID,
    device_id: str,
    cursor: str | None,
    credential: uuid.UUID | None,
    phones: PhoneSection,
) -> TitleRequests:
    """One page of the memories that want a draft from this phone, after ``cursor`` (a memory key). ``phones`` is
    the server setting section the route read.

    Raises:
        RequestRejectedError: 409 ``title_drafts_off``; 404 ``device_not_found``.
        CursorError: a cursor this list did not serve.
    """
    _require_on(phones)
    after = 0 if cursor is None else int(decode_cursor(cursor, sort_id=SORT_ID)[0])
    async with async_session_factory()() as session:
        rules = await eligibility(session, project)
        async with project_tx(session, project):
            await acks.device_key(session, project, device_id, credential)
            found = await repo.memories_wanting_drafts(
                session, project, after, MAX_TITLE_REQUESTS + 1
            )
            page = found[:MAX_TITLE_REQUESTS]
            policy = await settings_repo.location_policy_in(session, project)
            facts = await title_facts.read(session, project, page, rules, policy)
    return TitleRequests(
        items=[
            TitleRequest(
                memory_id=str(m.entity_id),
                facts_revision=facts_token(m.revision, policy),
                facts=facts[m.entity_key],
            )
            for m in page
        ],
        next_cursor=(
            encode_cursor(SORT_ID, [page[-1].entity_key]) if len(found) > len(page) else None
        ),
    )


def _uuid(memory_id: str) -> uuid.UUID | None:
    return parse_dashed(memory_id)


async def store(
    project: uuid.UUID, body: TitleDraftBatch, credential: uuid.UUID | None, phones: PhoneSection
) -> TitleDraftAnswer:
    """Keep each draft whose memory is still at the revision the phone read, and whose facts were read under a
    location policy no finer than today's; refuse the rest.

    Raises:
        RequestRejectedError: 409 ``title_drafts_off``; 404 ``device_not_found``.
    """
    _require_on(phones)
    async with async_session_factory()() as session, project_tx(session, project):
        device = await acks.device_key(session, project, body.device_id, credential)
        policy = await settings_repo.location_policy_in(session, project)
        rows = {
            wanted: {'memory_id': str(wanted), 'draft': i.draft, 'revision': revision}
            for i in body.items
            if (wanted := _uuid(i.memory_id)) is not None
            and (revision := facts_token_revision(i.facts_revision, policy)) is not None
        }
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
    async with async_session_factory()() as session:
        row = None if wanted is None else await served_row(session, project, wanted)
        if row is None:
            raise detail.not_found(memory_id)
        async with project_tx(session, project):
            found = await detail.readable_draft(session, project, row.entity_key)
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
