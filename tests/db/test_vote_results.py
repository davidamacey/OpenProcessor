"""The vote's rows against a real PostgreSQL (pending the wave run): a second pass over the same
frames writes nothing, a changed vote rewrites, the members of a vote are found by their id and a
person's reading is never touched by the writes.

The readings are canaries; no real value is stored.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
import pytest_asyncio
from _plan_seed import boxes, library
from _research_seed import make_project
from _storage_seed import analyser

from src.db.engine import dispose_engines
from src.db.repos import vote_results as repo
from src.db.session import async_session_factory, project_tx
from src.domain.region_text import vote_id_of


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

CAN = 'CANARYAAAA01'
CAN_B = 'CANARYAAAA07'


@pytest_asyncio.fixture
async def repo_env(pg_env):
    yield
    await dispose_engines()


@pytest.fixture
def world(pg: Any):
    """``(project, [box keys], analyser id)``: four items with one box each and one ``ocr``
    reading per box."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'vote-{uuid.uuid4().hex[:8]}')
        library(conn, project, rows=4)
        boxes(conn, project, analyser(conn, 'region_stage', 'region', '1'))
        reader = analyser(conn, 'text_reader', 'reader', '1')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT box_key FROM region_boxes WHERE project_id = %s ORDER BY box_key',
                (project,),
            )
        ]
        conn.execute(
            'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text, confidence, '
            "conf_char_min) SELECT box_key, project_id, 'ocr', %s, %s, 0.9, 0.8 "
            'FROM region_boxes WHERE project_id = %s',
            (reader, CAN_B, project),
        )
        return project, keys, reader


def _rows(keys: list[int], reader: int, vote_id: uuid.UUID, run: uuid.UUID, text: str) -> list:
    return [
        {
            'box_key': k,
            'analyser_id': reader,
            'text': text,
            'text_raw': text,
            'text_frame': CAN_B,
            'confidence': 0.9,
            'conf_char_min': 0.8,
            'tier': 'partial',
            'run_id': run,
            'vote_id': vote_id,
            'n_frames': len(keys),
            'n_agree': 2,
        }
        for k in keys
    ]


async def _tx(project, fn, *args):
    async with async_session_factory()() as session, project_tx(session, project):
        return await fn(session, project, *args)


async def test_a_second_pass_over_the_same_frames_writes_nothing_and_a_new_vote_rewrites(
    repo_env: None, world
) -> None:
    project, keys, reader = world
    vote = vote_id_of(project, keys, 'aligned_vote')
    first = _rows(keys, reader, vote, uuid.uuid4(), CAN)
    assert await _tx(project, repo.write_votes, first) == len(keys)
    again = _rows(keys, reader, vote, uuid.uuid4(), CAN)  # another run, the same vote
    assert await _tx(project, repo.write_votes, again) == 0
    changed = _rows(keys, reader, vote, uuid.uuid4(), CAN_B)
    assert await _tx(project, repo.write_votes, changed) == len(keys)


async def test_the_members_of_a_vote_are_found_by_its_id_and_removed_by_box(
    repo_env: None, world
) -> None:
    project, keys, reader = world
    vote = vote_id_of(project, keys[:3], 'best_frame')
    await _tx(project, repo.write_votes, _rows(keys[:3], reader, vote, uuid.uuid4(), CAN))
    assert await _tx(project, repo.vote_members, [vote]) == {vote: keys[:3]}
    assert await _tx(project, repo.items_of_boxes, keys[:3]) != []
    assert await _tx(project, repo.delete_votes, keys[:1]) == 1
    assert await _tx(project, repo.vote_members, [vote]) == {vote: keys[1:3]}


async def test_the_vote_rows_leave_the_readings_of_the_readers_as_they_were(
    repo_env: None, world, pg: Any
) -> None:
    project, keys, reader = world
    vote = vote_id_of(project, keys, 'aligned_vote')
    await _tx(project, repo.write_votes, _rows(keys, reader, vote, uuid.uuid4(), CAN))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = conn.execute(
            'SELECT reader, text FROM box_texts WHERE project_id = %s ORDER BY reader, box_key',
            (project,),
        ).fetchall()
    assert {r for r, _t in found} == {'ocr', 'vote'}
    assert {t for r, t in found if r == 'ocr'} == {CAN_B}
    assert {t for r, t in found if r == 'vote'} == {CAN}
