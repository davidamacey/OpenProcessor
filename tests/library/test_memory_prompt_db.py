"""A memory made from words against a database (pending the wave run): the eight photos of June 2019 of the
exclusion world. The text tower and the vector search are stood in for (the world holds no frame vectors):
the stand-in search runs the very conjuncts the job passes it over ``photo_state``, so what it returns is
what the eligibility keeps, and the rest of the job (the shots, the choice, the titles, the writes and the
lookup of the stored memory) is the real code.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

import pytest
from _exclusion_worlds import _sql, create_person_rule
from _memories_world import bound, meanings_off
from sqlalchemy import text
from test_memory_eligibility_db import _a_receipt, _meanings_have_seen_every_photo

from src.db.repos import library_memory_writes as writes
from src.db.repos.vector_search import Hit
from src.db.session import async_session_factory, project_tx
from src.services.library.memories import from_prompt as fp


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

TOWER = SimpleNamespace(pe_encoder=None, executor=None)
DAY = dt.date(2026, 6, 4)


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)

    async def frame_space() -> Any:
        return SimpleNamespace(model_key='pe_core_l14_336', model_version=1)

    async def encode(*_a: Any) -> Any:
        return SimpleNamespace(literal='[0.1]')

    async def search_space(
        session: Any, project: Any, _space: Any, _literal: str, where: Any, **_k: Any
    ) -> Any:
        rows = await session.execute(
            text(
                'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '
                f'AND {where.where or "TRUE"} ORDER BY s.photo_key'
            ),
            {**where.params, 'project': project},
        )
        return SimpleNamespace(hits=[Hit(int(k), 0.3) for k in rows.scalars()])

    monkeypatch.setattr(fp.search, 'frame_space', frame_space)
    monkeypatch.setattr(fp.search, 'encode_query_text', encode)
    monkeypatch.setattr(fp.search, 'search_space', search_space)


async def _make(world: dict[str, Any], subject: str = 'prompt:one') -> dict[str, Any]:
    async def no_rule(_prompt: str, _day: dt.date) -> None:
        return None

    async with bound(world):
        return await fp.make_memory(
            world['project'],
            subject=subject,
            prompt='the beach in summer',
            length='standard',
            tower=TOWER,  # type: ignore[arg-type]
            ask=no_rule,
            today=DAY,
        )


def _members(world: dict[str, Any]) -> set[int]:
    rows = _sql(
        world['pg'],
        'SELECT m.photo_key FROM memory_member_details m JOIN memory_details d '
        "ON d.entity_key = m.entity_key WHERE d.project_id = %s AND d.kind = 'prompt'",
        world['project'],
    )
    return {r[0] for r in rows}


async def test_the_words_make_a_memory_of_kind_prompt_of_the_librarys_photos(
    world: dict[str, Any],
) -> None:
    result = await _make(world)
    assert result['created'] == 1
    assert _members(world) <= set(world['keys'])
    assert len(_members(world)) >= fp.MIN_PHOTOS
    ((kind, title, source, subtitle, reasons),) = _sql(
        world['pg'],
        'SELECT d.kind, s.name, d.title_source, d.subtitle, d.reasons FROM memory_details d '
        'JOIN entity_state s '
        "ON s.entity_key = d.entity_key WHERE d.project_id = %s AND d.kind = 'prompt'",
        world['project'],
    )
    # the title is the person's words, so the subtitle does not repeat them (c40e2894e); the words
    # stay on the memory as the first reason
    assert (kind, source, subtitle) == ('prompt', 'template', None)
    assert title == result['title'] == 'The beach in summer'
    assert reasons['items'][0] == {'label': 'Your words', 'value': 'the beach in summer'}


async def test_a_job_that_runs_twice_makes_one_memory(world: dict[str, Any]) -> None:
    first = await _make(world)
    second = await _make(world)
    assert second['memory_id'] == first['memory_id']
    assert second['resumed'] is True
    ((count,),) = _sql(
        world['pg'],
        "SELECT count(*) FROM memory_details WHERE project_id = %s AND kind = 'prompt'",
        world['project'],
    )
    assert count == 1


async def test_two_requests_make_two_memories(world: dict[str, Any]) -> None:
    first = await _make(world, 'prompt:one')
    second = await _make(world, 'prompt:two')
    assert first['memory_id'] != second['memory_id']


async def test_a_memory_of_words_does_not_use_a_slot_of_the_nights_new_memories(
    world: dict[str, Any],
) -> None:
    assert (await _make(world))['created'] == 1
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=1)
    async with async_session_factory()() as session, project_tx(session, world['project']):
        assert await writes.created_since(session, world['project'], since) == 0


async def test_a_blocked_person_is_never_in_a_memory_of_words(world: dict[str, Any]) -> None:
    ana_assigned, ana_suggested = world['keys'][:2]
    await create_person_rule(world, 'block')
    assert (await _make(world))['created'] == 1
    assert not _members(world) & {ana_assigned, ana_suggested}


async def test_a_receipt_is_never_in_a_memory_of_words(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch, on=True)
    receipt = world['keys'][4]
    _meanings_have_seen_every_photo(world, _a_receipt(world, receipt))
    assert (await _make(world))['created'] == 1
    assert receipt not in _members(world)


async def test_words_that_leave_too_few_eligible_photos_make_no_memory(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    await create_person_rule(world, 'block')  # two photos of eight go
    meanings_off(monkeypatch, on=True)
    _meanings_have_seen_every_photo(world, _a_receipt(world, world['keys'][4]))  # and one more
    result = await _make(world)
    assert result['skipped'] == 'too_few_photos'
    assert _members(world) == set()
