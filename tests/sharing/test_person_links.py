"""Shared people (chapter 15, lane L-SP): ``linked_names`` and the links behind it.

Two libraries, the owner's and the recipient's. A recipient's person is linked to a person of the owner's library
(``person_links``, only in the recipient's library); in a photo shared with the recipient the owner's person
carries the recipient's own name. These are database tests (``-m db``, pending the wave run).
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _library_gf_seed import library_project

from src.services.sharing.people import linked_names


pytestmark = pytest.mark.db


def _one(conn: Any, statement: str, *args: Any) -> Any:
    return conn.execute(statement, args).fetchone()[0]


def _person(conn: Any, project: uuid.UUID, name: str | None) -> tuple[int, uuid.UUID]:
    key, entity_id = conn.execute(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'person') RETURNING entity_key, entity_id",
        (project,),
    ).fetchone()
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'person', %s, 'active', 1, now())",
        (key, project, name),
    )
    return key, entity_id


def _link(
    conn: Any, world: dict[str, Any], mine: int, theirs: uuid.UUID, state: str = 'accepted'
) -> int:
    return _one(
        conn,
        'INSERT INTO person_links (project_id, person_entity_key, other_project_id, '
        'other_person_entity_id, state) VALUES (%s, %s, %s, %s, %s) RETURNING link_key',
        world['recipient'], mine, world['owner'], theirs, state,
    )  # fmt: skip


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> Any:
    """The owner's library holds "Mum's Anna"; the recipient's holds "Anna". Neither is linked yet."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        owner = library_project(pg, 'sp-owner')
        recipient = library_project(pg, 'sp-recipient')
        theirs, theirs_id = _person(conn, owner, "Mum's Anna")
        mine, _ = _person(conn, recipient, 'Anna')
        yield {
            'pg': pg,
            'conn': conn,
            'owner': owner,
            'recipient': recipient,
            'theirs': theirs,
            'theirs_id': theirs_id,
            'mine': mine,
        }


async def _names(world: dict[str, Any], *keys: int) -> dict[int, str]:
    return await linked_names(world['recipient'], world['owner'], keys or [world['theirs']])


@pytest.mark.asyncio
async def test_an_accepted_link_serves_the_recipients_own_name_never_the_owners(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    assert await _names(world) == {world['theirs']: 'Anna'}


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['proposed', 'refused'])
async def test_a_link_the_recipient_has_not_accepted_serves_no_name(
    world: dict[str, Any], state: str
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'], state)
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_a_never_share_person_serves_no_name_even_when_accepted(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    world['conn'].execute(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (%s, %s)',
        (world['owner'], world['theirs']),
    )
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_a_person_an_exclusion_rule_names_serves_no_name_even_when_accepted(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    world['conn'].execute(
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, enabled, revision) '
        "VALUES (%s, 'person', %s::jsonb, 'block', false, 1)",
        (world['owner'], f'{{"entity_key": {world["theirs"]}}}'),
    )
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_an_unnamed_person_of_the_recipient_serves_no_name(world: dict[str, Any]) -> None:
    unnamed, _ = _person(world['conn'], world['recipient'], None)
    _link(world['conn'], world, unnamed, world['theirs_id'])
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_a_link_of_another_library_names_nothing_for_a_stranger(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    stranger = library_project(world['pg'], 'sp-stranger')
    assert await linked_names(stranger, world['owner'], [world['theirs']]) == {}


@pytest.mark.asyncio
async def test_the_answer_holds_only_the_asked_persons_and_an_empty_ask_reads_nothing(
    world: dict[str, Any],
) -> None:
    other_key, other_id = _person(world['conn'], world['owner'], 'Bob')
    mine_bob, _ = _person(world['conn'], world['recipient'], 'Bobby')
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    _link(world['conn'], world, mine_bob, other_id)
    assert await _names(world, world['theirs']) == {world['theirs']: 'Anna'}
    assert await _names(world, world['theirs'], other_key) == {
        world['theirs']: 'Anna',
        other_key: 'Bobby',
    }
    assert await linked_names(world['recipient'], world['owner'], []) == {}


@pytest.mark.asyncio
async def test_no_face_moves_and_no_person_changes(world: dict[str, Any]) -> None:
    tables = 'SELECT count(*), coalesce(sum(entity_key), 0) FROM entities WHERE project_id = %s'
    before = [
        world['conn'].execute(tables, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
    state = (
        "SELECT string_agg(name, ',' ORDER BY entity_key) FROM entity_state WHERE project_id = %s"
    )
    names = [
        world['conn'].execute(state, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    await _names(world)
    assert before == [
        world['conn'].execute(tables, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
    assert names == [
        world['conn'].execute(state, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
