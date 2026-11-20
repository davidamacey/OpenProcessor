"""The writers of the text-search copies against a real PostgreSQL (pending the wave run).

A box text the region stage stores reaches ``txt.item_box_text`` through ``store_states`` and is found
by fragment; an item-crop OCR line written by ``replace_item_lines`` reaches ``txt.item_line_text`` and
is found by word prefix. A later write with no text removes the copy (15b section 8).
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo
from sqlalchemy import text

from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.repos.text_search import replace_item_lines
from src.db.session import async_session_factory, project_tx
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

BOX = (0.2, 0.2, 0.4, 0.4)
LINE = {'text': 'Smith Motors', 'box_norm': [0.1, 0.1, 0.5, 0.2], 'confidence': 0.9}


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return world, item_key, det, reader


async def _write_box(
    project: uuid.UUID, item_key: int, det: int, reader: int, read: str | None
) -> None:
    texts = [] if read is None else [{'reader': 'ocr', 'analyser_id': reader, 'text': read}]
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session,
            [RegionItemResult(item_key, det, [NewBox(BOX, 'accepted', texts=texts)])],
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


async def _found(project: uuid.UUID, sql: str, arg: Any) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        return list((await session.execute(text(sql), {'q': arg})).scalars())


@pytest.mark.asyncio
async def test_a_stored_box_text_is_found_by_fragment_and_leaves_with_the_text(
    seeded: Any,
) -> None:
    project, item_key, det, reader = seeded
    await _write_box(project, item_key, det, reader, 'ab-12 cd')
    found = await _found(project, 'SELECT * FROM txt.fragment_items(:q, 10)', '12C')
    assert found == [item_key]

    await _write_box(project, item_key, det, reader, None)
    assert await _found(project, 'SELECT * FROM txt.fragment_items(:q, 10)', '12C') == []


@pytest.mark.asyncio
async def test_an_item_crop_line_is_found_by_word_and_a_new_read_replaces_it(seeded: Any) -> None:
    project, item_key, _det, reader = seeded
    async with async_session_factory()() as session, project_tx(session, project):
        await replace_item_lines(session, project, reader, {item_key: [LINE]})
    assert await _found(project, 'SELECT * FROM txt.word_items(:q, 10)', ['SMI', 'MOT']) == [
        item_key
    ]

    async with async_session_factory()() as session, project_tx(session, project):
        await replace_item_lines(session, project, reader, {item_key: []})
    assert await _found(project, 'SELECT * FROM txt.word_items(:q, 10)', ['SMI']) == []
    async with async_session_factory()() as session, project_tx(session, project):
        lines = await session.execute(
            text('SELECT count(*) FROM text_lines WHERE item_key = :k'), {'k': item_key}
        )
        assert lines.scalar_one() == 0
