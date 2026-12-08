"""Chapter 8's two folds against a real PostgreSQL (pending the wave run).

A note on an event, trip or memory is a claim folded into ``entity_state.note``; a birth date is a claim
folded into ``person_details``. Both are written in the transaction of the claim, so an undo and a redo move the
stored row each time, a refold from the claims alone gives the same row, a merged person keeps no row of its own
and a forgotten person leaves none.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from _library_gf_seed import library_project
from _storage_seed import analyser

from src.db.repos.gallery_state import create_machine_entity, store_entity_states
from src.db.repos.person_details import read_birth_dates
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders_entity, claim_builders_library_advanced as adv
from src.domain.fold_gallery_state import BirthDateRow
from src.services.erasure import files, runner
from src.services.record import human


if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 90


def _rows(pg: Any, sql: str, *args: Any) -> list[Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, args).fetchall()


def _entity(pg: Any, project: uuid.UUID, kind: str) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        generator = analyser(conn, kind='memories', name=f'{kind}-generator')

    async def make() -> int:
        async with async_session_factory()() as session, project_tx(session, project):
            ref = await create_machine_entity(
                session, project, kind, f'A {kind}', {'analyser_id': generator}
            )
            return ref.entity_key

    return asyncio.run(asyncio.wait_for(make(), TIMEOUT_S))


def _act(project: uuid.UUID, key: int, draft_for: Callable[[str], Any]) -> Any:
    async def build(_session: Any, op_id: str) -> Any:
        return lambda _seen: [draft_for(op_id)]

    return asyncio.run(
        asyncio.wait_for(
            human.run_gallery_one(
                project,
                kind='annotate',
                params={},
                subjects=human.GallerySubjects(entity_keys=(key,)),
                build_for=build,
            ),
            TIMEOUT_S,
        )
    )


def _undo(project: uuid.UUID, op_id: uuid.UUID) -> None:
    asyncio.run(asyncio.wait_for(human.undo_gallery_operation(project, op_id), TIMEOUT_S))


def _refold(project: uuid.UUID, key: int) -> None:
    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await store_entity_states(session, project, [key])

    asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def _note_of(pg: Any, key: int) -> Any:
    return _rows(pg, 'SELECT note FROM entity_state WHERE entity_key = %s', key)[0][0]


def _born_of(pg: Any, key: int) -> list[Any]:
    return _rows(
        pg,
        'SELECT birth_month, birth_day, birth_year FROM person_details WHERE entity_key = %s',
        key,
    )


def _note(kind: str, key: int, text: str | None) -> Callable[[str], Any]:
    return lambda op: adv.entity_note_set(key, entity_kind=kind, note=text, op_id=op)


def _born(key: int, month: int | None, day: int | None, year: int | None) -> Callable[[str], Any]:
    return lambda op: adv.person_birth_date_set(
        key, entity_kind='person', month=month, day=day, year=year, op_id=op
    )


@pytest.mark.parametrize('kind', ['event', 'trip', 'memory'])
def test_a_note_follows_its_claims_an_undo_and_a_redo(pg, kind: str) -> None:
    project = library_project(pg, f'note-{kind}')
    key = _entity(pg, project, kind)
    _refold(project, key)
    assert _note_of(pg, key) is None
    first = _act(project, key, _note(kind, key, 'The first note'))
    assert _note_of(pg, key) == 'The first note'
    second = _act(project, key, _note(kind, key, 'The second note'))
    assert _note_of(pg, key) == 'The second note'
    _undo(project, second.op_id)
    assert _note_of(pg, key) == 'The first note'
    _act(project, key, _note(kind, key, 'The redone note'))
    assert _note_of(pg, key) == 'The redone note'
    _refold(project, key)
    assert _note_of(pg, key) == 'The redone note'
    cleared = _act(project, key, _note(kind, key, None))
    assert _note_of(pg, key) is None
    _undo(project, cleared.op_id)
    assert _note_of(pg, key) == 'The redone note'
    _undo(project, first.op_id)
    assert _note_of(pg, key) == 'The redone note'


def test_a_refold_of_a_memory_keeps_its_note_beside_its_state_and_title(pg) -> None:
    project = library_project(pg, 'note-memory')
    key = _entity(pg, project, 'memory')
    _act(project, key, _note('memory', key, 'Kept'))
    _act(project, key, lambda op: adv.memory_state_set(key, state='saved', op_id=op))
    _act(
        project,
        key,
        lambda op: claim_builders_entity.entity_described(key, description='a subtitle', op_id=op),
    )
    for _ in range(2):
        _refold(project, key)
        assert _rows(
            pg, 'SELECT note, state, description FROM entity_state WHERE entity_key = %s', key
        ) == [('Kept', 'saved', 'a subtitle')]


def test_a_birth_date_follows_its_claims_an_undo_a_redo_and_a_refold(pg) -> None:
    project = library_project(pg, 'born')
    person = _entity(pg, project, 'person')
    assert _born_of(pg, person) == []
    first = _act(project, person, _born(person, 3, 14, 2019))
    assert _born_of(pg, person) == [(3, 14, 2019)]
    second = _act(project, person, _born(person, 4, 1, None))
    assert _born_of(pg, person) == [(4, 1, None)]
    _undo(project, second.op_id)
    assert _born_of(pg, person) == [(3, 14, 2019)]
    _act(project, person, _born(person, 5, 9, 2020))
    assert _born_of(pg, person) == [(5, 9, 2020)]
    _refold(project, person)
    assert _born_of(pg, person) == [(5, 9, 2020)]
    cleared = _act(project, person, _born(person, None, None, None))
    assert _born_of(pg, person) == []
    _undo(project, cleared.op_id)
    assert _born_of(pg, person) == [(5, 9, 2020)]
    _undo(project, first.op_id)
    assert _born_of(pg, person) == [(5, 9, 2020)]


def test_the_stored_dates_are_read_by_a_set_of_keys(pg) -> None:
    project = library_project(pg, 'born-read')
    one, two, none = (_entity(pg, project, 'person') for _ in range(3))
    _act(project, one, _born(one, 1, 2, None))
    _act(project, two, _born(two, 12, 31, 1999))

    async def read() -> dict[int, BirthDateRow]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await read_birth_dates(session, [one, two, none])

    assert asyncio.run(asyncio.wait_for(read(), TIMEOUT_S)) == {
        one: BirthDateRow(1, 2, None),
        two: BirthDateRow(12, 31, 1999),
    }


def test_a_merged_person_keeps_no_row_the_survivor_keeps_its_own_and_an_undo_brings_it_back(
    pg,
) -> None:
    project = library_project(pg, 'born-merge')
    survivor, merged, plain = (_entity(pg, project, 'person') for _ in range(3))
    _act(project, merged, _born(merged, 3, 14, 2019))
    _act(project, plain, _born(plain, 6, 1, None))
    assert _born_of(pg, survivor) == []
    survivor_id = _rows(pg, 'SELECT entity_id FROM entities WHERE entity_key = %s', survivor)[0][0]
    merge = _act(
        project,
        merged,
        lambda op: claim_builders_entity.entity_merged(
            merged, into_entity_id=survivor_id, op_id=op
        ),
    )
    assert _born_of(pg, merged) == []
    assert _born_of(pg, survivor) == []
    assert _born_of(pg, plain) == [(6, 1, None)]
    _act(project, survivor, _born(survivor, 8, 8, 1980))
    assert _born_of(pg, survivor) == [(8, 8, 1980)]
    _undo(project, merge.op_id)
    assert _born_of(pg, merged) == [(3, 14, 2019)]
    assert _born_of(pg, survivor) == [(8, 8, 1980)]


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=0)
    client.forget_originals = AsyncMock(return_value=0)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


def test_forgetting_a_person_leaves_no_birth_date_and_no_claim_of_it(pg, front: MagicMock) -> None:
    project = library_project(pg, 'born-forget')
    person, other = _entity(pg, project, 'person'), _entity(pg, project, 'person')
    _act(project, person, _born(person, 3, 14, 2019))
    _act(project, other, _born(other, 4, 15, None))
    job = uuid.uuid4()
    _rows(
        pg,
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test') "
        'RETURNING id',
        job,
        project,
    )
    asyncio.run(
        asyncio.wait_for(runner.erase_person(job, project, person, keep_faces=False), TIMEOUT_S)
    )
    assert _born_of(pg, person) == []
    claims = 'SELECT count(*) FROM claims WHERE subject_entity_key = %s'
    assert _rows(pg, claims, person) == [(0,)]
    assert _born_of(pg, other) == [(4, 15, None)]
    assert _rows(pg, claims, other) == [(1,)]
