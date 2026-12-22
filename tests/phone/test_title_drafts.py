"""Title drafts on a real PostgreSQL (pending the wave run): who is asked, what is kept, what is served in
the memory's detail and what dismiss does (chapter 17 INTERFACE section 7). The facts a draft is asked for and the
use of a draft with its undo are in ``tests/library/test_memory_title_draft.py`` (they need the library's world)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
from src.schemas.curation.phone_titles import TitleDraftBatch, TitleDraftItem
from src.services.library.memories import detail
from src.services.phone import titles


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _helpers() -> Any:
    from tests.phone import test_sync_marks

    return test_sync_marks


def _device(pg: Any, project: uuid.UUID) -> str:
    device_id = str(uuid.uuid4())
    sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, '
        "os_version, app_version) VALUES (%s, %s, gen_random_uuid(), 'phone', 'ios', '26.1', '1.0')",
        project,
        device_id,
    )
    return device_id


def _memory(pg: Any, project: uuid.UUID, stage: str = 'ready') -> tuple[int, str]:
    key, wire = sql(
        pg,
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'memory') RETURNING entity_key, entity_id",
        project,
    )[0]
    sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'memory', 'June 2026', 'suggested', 3, now())",
        key,
        project,
    )
    sql(
        pg,
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        "title_source, reasons, generator_version, analyser_id, stage) VALUES (%s, %s, 'trip', "
        "'2026-06-10', '2026-06-14', 1.0, 'template', '[]', 'v', %s, %s)",
        key,
        project,
        _helpers()._analyser(pg),
        stage,
    )
    return key, str(wire)


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 60))


def _view(project: uuid.UUID, key: int, revision: int) -> Any:
    async def run() -> Any:
        async with async_session_factory()() as session, project_tx(session, project):
            return await detail.draft_view(session, project, key, revision)

    return _run(run())


@pytest.fixture
def project(pg: Any) -> Iterator[uuid.UUID]:
    """A library, bound for the test as a request would bind it: the services read the project's own
    settings (the meanings switch) through the bound record."""
    library = _helpers()._library(pg)
    [(slug,)] = sql(pg, 'SELECT slug FROM projects WHERE id = %s', library)
    with bind_project(replace(new_project_record(slug, base_curation_config()), kind='library')):
        yield library


def test_only_ready_memories_without_a_live_draft_are_asked_for(
    pg: Any, project: uuid.UUID
) -> None:
    device_id = _device(pg, project)
    _key, wire = _memory(pg, project)
    _memory(pg, project, stage='draft')
    page = _run(titles.requests(project, device_id, None, None, PhoneSection()))
    assert [(r.memory_id, r.facts_revision) for r in page.items] == [(wire, 3)]
    assert page.items[0].facts.period == 'June 2026'
    assert page.next_cursor is None
    answer = _run(
        titles.store(
            project,
            TitleDraftBatch(
                device_id=device_id,
                items=[TitleDraftItem(memory_id=wire, facts_revision=3, draft='Five days')],
            ),
            None,
            PhoneSection(),
        )
    )
    assert answer.stored == 1
    assert _run(titles.requests(project, device_id, None, None, PhoneSection())).items == []


def test_a_draft_of_an_older_revision_is_refused_and_a_stale_offer_is_asked_again(
    pg: Any, project: uuid.UUID
) -> None:
    device_id = _device(pg, project)
    key, wire = _memory(pg, project)
    item = TitleDraftItem(memory_id=wire, facts_revision=2, draft='Old')
    answer = _run(
        titles.store(
            project, TitleDraftBatch(device_id=device_id, items=[item]), None, PhoneSection()
        )
    )
    assert (answer.stored, [r.code for r in answer.refused]) == (0, ['title_facts_changed'])
    _run(
        titles.store(
            project,
            TitleDraftBatch(
                device_id=device_id, items=[item.model_copy(update={'facts_revision': 3})]
            ),
            None,
            PhoneSection(),
        )
    )
    assert _view(project, key, 3).state == 'offered'
    sql(pg, 'UPDATE entity_state SET revision = 4 WHERE entity_key = %s', key)
    assert _view(project, key, 4) is None
    assert [
        r.facts_revision
        for r in _run(titles.requests(project, device_id, None, None, PhoneSection())).items
    ] == [4]


def test_setting_an_offer_dismissed_serves_it_so_and_does_not_ask_again(
    pg: Any, project: uuid.UUID
) -> None:
    from src.db.repos import phone_hints

    device_id = _device(pg, project)
    key, wire = _memory(pg, project)
    item = TitleDraftItem(memory_id=wire, facts_revision=3, draft='Five days')
    _run(
        titles.store(
            project, TitleDraftBatch(device_id=device_id, items=[item]), None, PhoneSection()
        )
    )

    async def dismiss() -> tuple[bool, bool]:
        async with async_session_factory()() as session, project_tx(session, project):
            first = await phone_hints.set_draft_state(session, key, 'dismissed')
            again = await phone_hints.set_draft_state(session, key, 'used')
        return first, again

    assert _run(dismiss()) == (True, False)  # only an offered draft changes state
    assert _view(project, key, 3).state == 'dismissed'
    assert _run(titles.requests(project, device_id, None, None, PhoneSection())).items == []
