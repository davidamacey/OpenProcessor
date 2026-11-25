"""The purge of text on an object against PostgreSQL (pending the wave run).

A library in ``raw`` holds readings in every sink: a worker's reading of a machine box (``box_texts``,
``box_state``, the fragment copy), a drawn box whose creation claim carries text, a typed reading
(``box_text_set``) and a whole-photo line on a box (``text_lines``, ``photo_search``). The mode goes to
``off`` and one purge chunk runs under the erasure guard: no sink holds the marker afterwards, every
count is zero, the boxes keep their geometry (a box moved after it was drawn is still where it was
moved: the rewritten claim chain keeps its order) and a second chunk finds nothing. Synthetic marks.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _identity_text_world import DRAWN_MOVED, SINKS, holders, marked_profile, planted
from sqlalchemy import text

from src.db.repos.erasure import set_guard
from src.db.session import async_session_factory, project_tx
from src.services.curation import identity_text_purge as purge


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]
__all__ = ['marked_profile', 'planted']


async def chunk(project: uuid.UUID, photo_key: int, row: uuid.UUID) -> dict[str, int]:
    async with async_session_factory()() as session, project_tx(session, project):
        await set_guard(session, row)
        return await purge.purge_chunk(session, project, [photo_key])


async def boxes(project: uuid.UUID) -> dict[str, tuple[Any, str]]:
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await session.execute(text('SELECT box_id, bbox, state FROM box_state'))
        return {r.box_id: ([round(x, 2) for x in r.bbox], r.state) for r in rows}


def test_the_planted_readings_are_in_every_sink_before_the_purge(planted: Any) -> None:
    project, _photo, _row = planted
    held = asyncio.run(holders(project))
    assert all(held[sink] >= 1 for sink in SINKS), held


def test_one_chunk_leaves_no_sink_holding_the_marker_and_counts_zero_after(planted: Any) -> None:
    project, photo_key, row = planted
    done = asyncio.run(chunk(project, photo_key, row))
    assert asyncio.run(holders(project)) == dict.fromkeys(SINKS, 0)
    assert {done[f'after_{s}'] for s in purge.rows.SINKS} == {0}
    assert done['before_box_texts'] == 1
    assert done['before_claims_text_set'] == 1
    assert done['before_claims_created_with_text'] == 1
    assert done['before_lines'] == 1
    assert done['claims_rewritten'] == 1


def test_the_boxes_stay_where_they_were_put_and_moved(planted: Any) -> None:
    project, photo_key, row = planted
    before = asyncio.run(boxes(project))
    asyncio.run(chunk(project, photo_key, row))
    after = asyncio.run(boxes(project))
    assert after == before
    assert after['b8'][0] == [round(x, 2) for x in DRAWN_MOVED]


def test_a_second_chunk_finds_nothing(planted: Any) -> None:
    project, photo_key, row = planted
    asyncio.run(chunk(project, photo_key, row))
    again = asyncio.run(chunk(project, photo_key, row))
    assert {v for k, v in again.items() if k.startswith('before_')} == {0}
    assert again['box_texts_deleted'] == again['claims_rewritten'] == again['lines_removed'] == 0
