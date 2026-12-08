"""Sink S5 against PostgreSQL (pending the wave run): the region write scrubs the photo's text lines.

A photo's whole-photo lines are stored at ingest, before any box exists. In ``off`` the region write that
makes a box on a profile marking text on an object deletes the lines that lie at least half inside the
box and rebuilds the photo's search document; a line elsewhere on the photo stays, in ``raw`` nothing is
deleted, and a second write changes nothing. Synthetic marks. A project with no policy row reads as ``raw`` (6 Dec), so the ``off`` tests set the row.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _identity_text_world import marked_profile, seed_item, set_mode
from sqlalchemy import text

from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]
__all__ = ['marked_profile']

BOX = (0.2, 0.2, 0.4, 0.4)
ON_THE_BOX = [0.22, 0.22, 0.38, 0.30]
MOSTLY_OFF_THE_BOX = [0.34, 0.30, 0.54, 0.40]
OFF_THE_BOX = [0.60, 0.60, 0.90, 0.70]
MARK = 'ZZ99QQ88'
NEAR_MISS = 'NEARMISS11'
ELSEWHERE = 'ELSEWHERE22'


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int]:
    project, item_key, det, reader, photo_key = seed_item(pg_env, world)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        for seq, (line, box) in enumerate(
            ((MARK, ON_THE_BOX), (NEAR_MISS, MOSTLY_OFF_THE_BOX), (ELSEWHERE, OFF_THE_BOX))
        ):
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
                'VALUES (%s, %s, %s, %s, %s, %s::real[])',
                (project, photo_key, reader, seq, line, box),
            )
        conn.execute(
            "INSERT INTO photo_search (photo_key, project_id, doc) VALUES (%s, %s, to_tsvector('simple', %s))",
            (photo_key, project, f'{MARK} {NEAR_MISS} {ELSEWHERE}'),
        )
    return project, item_key, det


async def draw_box(project: uuid.UUID, item_key: int, det: int) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session, [RegionItemResult(item_key, det, [NewBox(BOX, 'accepted')])]
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


async def left(project: uuid.UUID) -> tuple[set[str], set[str]]:
    """The lines that remain and the marks the photo's search document still holds."""
    async with async_session_factory()() as session, project_tx(session, project):
        lines = set((await session.execute(text('SELECT text FROM text_lines'))).scalars())
        docs = list((await session.execute(text('SELECT doc::text FROM photo_search'))).scalars())
    return lines, {m for m in (MARK, NEAR_MISS, ELSEWHERE) if any(m.lower() in d for d in docs)}


def test_in_off_the_lines_on_the_box_go_and_the_search_document_is_rebuilt(seeded: Any) -> None:
    project, item_key, det = seeded
    asyncio.run(set_mode(project, 'off'))
    asyncio.run(draw_box(project, item_key, det))
    lines, words = asyncio.run(left(project))
    assert lines == {NEAR_MISS, ELSEWHERE}
    assert words == {NEAR_MISS, ELSEWHERE}


def test_a_second_write_changes_nothing(seeded: Any) -> None:
    project, item_key, det = seeded
    asyncio.run(set_mode(project, 'off'))
    asyncio.run(draw_box(project, item_key, det))
    first = asyncio.run(left(project))
    asyncio.run(draw_box(project, item_key, det))
    assert asyncio.run(left(project)) == first


def test_with_no_policy_row_the_default_is_raw_and_no_line_is_deleted(seeded: Any) -> None:
    project, item_key, det = seeded
    asyncio.run(draw_box(project, item_key, det))
    lines, words = asyncio.run(left(project))
    assert lines == {MARK, NEAR_MISS, ELSEWHERE}
    assert words == {MARK, NEAR_MISS, ELSEWHERE}


def test_in_raw_no_line_is_deleted(seeded: Any) -> None:
    project, item_key, det = seeded
    asyncio.run(set_mode(project, 'raw'))
    asyncio.run(draw_box(project, item_key, det))
    lines, words = asyncio.run(left(project))
    assert lines == {MARK, NEAR_MISS, ELSEWHERE}
    assert words == {MARK, NEAR_MISS, ELSEWHERE}
