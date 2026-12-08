"""The memory read by its wire id takes the persons the library's rules keep out (pending the wave run: needs PostgreSQL 18).

``library_memory_views.memory_row`` is the one read behind the memory page and every memory route. It answers ``None`` for a
memory about an excluded person, or about a group with an excluded member, exactly as the lists do
(``NOT_ABOUT_EXCLUDED``). Run as the application role under row-level security through ``project_tx``; the statement's
plan is ``test_memory_plans.py`` ("memory by its id").
"""

from __future__ import annotations

import uuid
from typing import Any

import _graph_plan as seed
import psycopg
import pytest

from src.db.repos import library_memory_views as views
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PERSONS = 6
GROUP_SIZE = 3


def _memory(conn: Any, library: seed.Seeded, name: str, about: int) -> uuid.UUID:
    ((key, wire_id),) = conn.execute(
        'INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, %s, %s) '
        'RETURNING entity_key, entity_id',
        (library.project, 'memory', library.analyser),
    ).fetchall()
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, member_count, '
        "revision, updated_at) VALUES (%s, %s, 'memory', %s, %s, 'suggested', 3, 1, now())",
        (key, library.project, name, name),
    )
    conn.execute(
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        "title_source, reasons, generator_version, analyser_id) VALUES (%s, %s, 'period', "
        "DATE '2026-01-01', DATE '2026-01-08', 1.0, 'template', "
        "jsonb_build_object('subject', 'x', 'items', '[]'::jsonb), 'plan', %s)",
        (key, library.project, library.analyser),
    )
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, support, '
        "analyser_id, built_on) VALUES (%s, %s, 'about', %s, 1, '{}', %s, current_date)",
        (library.project, key, about, library.analyser),
    )
    return wire_id


@pytest.fixture(scope='module')
def world(pg):
    """Six persons, one group of the first three, and a memory about a person, one about the group and one about a
    person who is in no group."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        library = seed.library(conn, 'memory-by-id', PERSONS, 20, 2)
        (group,) = seed.group_entities(conn, library, 1, GROUP_SIZE, 1)
        yield {
            'project': library.project,
            'persons': library.persons,
            'about_member': _memory(conn, library, 'about a member', library.persons[0]),
            'about_group': _memory(conn, library, 'about the group', group),
            'about_other': _memory(conn, library, 'about another', library.persons[PERSONS - 1]),
        }


async def _served(world: dict[str, Any], excluded: list[int]) -> dict[str, bool]:
    async with (
        async_session_factory()() as session,
        project_tx(session, world['project']),
    ):
        return {
            name: await views.memory_row(session, world['project'], world[name], excluded)
            is not None
            for name in ('about_member', 'about_group', 'about_other')
        }


async def test_with_nobody_excluded_every_memory_is_served(world) -> None:
    assert await _served(world, []) == {
        'about_member': True,
        'about_group': True,
        'about_other': True,
    }


async def test_a_memory_about_an_excluded_person_is_not_served(world) -> None:
    got = await _served(world, [world['persons'][PERSONS - 1]])
    assert got == {'about_member': True, 'about_group': True, 'about_other': False}


async def test_a_memory_about_a_group_with_an_excluded_member_is_not_served(world) -> None:
    got = await _served(world, [world['persons'][0]])
    assert got == {'about_member': False, 'about_group': False, 'about_other': True}


async def test_a_person_in_no_group_and_no_memory_changes_nothing(world) -> None:
    got = await _served(world, [world['persons'][GROUP_SIZE]])
    assert got == {'about_member': True, 'about_group': True, 'about_other': True}


async def test_the_excluded_persons_may_repeat_and_come_in_any_order(world) -> None:
    got = await _served(world, [world['persons'][0], world['persons'][0], world['persons'][2]])
    assert got['about_group'] is False
