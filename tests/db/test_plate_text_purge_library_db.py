"""Plate text in a library against PostgreSQL (pending the wave run).

A library is marked as plate text by its kind, whatever its region profile (the purge's scope needs
none). A worker reads text only under an active region profile, and the fold refuses a reading with none,
so the world has one. With the policy row
``off`` a worker's reading is never stored; with no row (``raw``, the default) it is. It holds a marker in every sink (the
world of ``_plate_text_world``); the mode goes to ``off``, the purge's scope is every item of the
library, and one chunk leaves sinks S1 to S4 at zero: ``box_texts``, the text columns of
``box_state``, the claims' text, the fragment copy and ``photo_search``, whose count the purge also reports
(``before_photo_search``); the whole-photo copy-text line on a box stays (plan 15b). Synthetic marks.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _plate_text_world import (
    MACHINE,
    SINKS,
    copy_text_held,
    holders,
    marked_profile,
    marks,
    planted,
    seed_item,
    set_mode,
)

from src.config.project_context import current_project
from src.db.repos.erasure import set_guard
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.services.curation import plate_text_purge as purge
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'library')]
__all__ = ['marked_profile', 'planted']


@pytest.fixture
def library(
    pg_env: Any, world: uuid.UUID, marked_profile: None, monkeypatch: pytest.MonkeyPatch
) -> uuid.UUID:
    """The world's project made a library, in its row and in the bound record, under the active region
    profile a worker's readings need."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (world,))
    monkeypatch.setattr(current_project().record, 'kind', 'library', raising=False)
    return world


async def scoped_chunk(
    project: uuid.UUID, photo_key: int, row: uuid.UUID, retention_days: int | None = None
) -> dict[str, int]:
    async with async_session_factory()() as session, project_tx(session, project):
        classes = await purge.purge_scope(session, project)
        assert classes == ()
        await set_guard(session, row)
        return await purge.purge_chunk(session, project, [photo_key], classes, retention_days)


async def store_a_reading(project: uuid.UUID, item_key: int, det: int, reader: int) -> None:
    texts = [{'reader': 'ocr', 'analyser_id': reader, 'text': marks(project).read}]
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session, [RegionItemResult(item_key, det, [NewBox(MACHINE, 'accepted', texts=texts)])]
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


def test_a_library_with_policy_row_off_stores_no_reading(pg_env: Any, library: uuid.UUID) -> None:
    project, item_key, det, reader, _photo = seed_item(pg_env, library)
    asyncio.run(set_mode(project, 'off'))
    asyncio.run(store_a_reading(project, item_key, det, reader))
    held = asyncio.run(holders(project))
    assert (held['box_texts'], held['box_state'], held['search_copy']) == (0, 0, 0)


def test_a_library_with_no_policy_row_stores_the_reading_by_default(
    pg_env: Any, library: uuid.UUID
) -> None:
    project, item_key, det, reader, _photo = seed_item(pg_env, library)
    asyncio.run(store_a_reading(project, item_key, det, reader))
    held = asyncio.run(holders(project))
    assert (held['box_texts'], held['box_state']) == (1, 1)


def test_a_library_reading_is_in_the_photos_word_search_copy(
    pg_env: Any, library: uuid.UUID
) -> None:
    project, item_key, det, reader, _photo = seed_item(pg_env, library)
    asyncio.run(store_a_reading(project, item_key, det, reader))
    held = asyncio.run(holders(project))
    assert held['photo_search'] == 1, held


def test_the_library_purge_scopes_every_item_and_zeroes_every_sink(planted: Any) -> None:
    project, photo_key, row = planted
    before = asyncio.run(holders(project))
    assert all(before[sink] >= 1 for sink in SINKS), before
    done = asyncio.run(scoped_chunk(project, photo_key, row))
    assert asyncio.run(holders(project)) == dict.fromkeys(SINKS, 0)
    assert {done[f'after_{s}'] for s in purge.rows.SINKS} == {0}
    assert done['before_box_texts'] == 1
    assert asyncio.run(copy_text_held(project)) == {'text_lines': 1, 'photo_search': 1}
    # apply rebuilt the planted photo's word-search document with its box text (a library), so the
    # purge counts it before and rebuilds it without the reading.
    assert (done['before_photo_search'], done['after_photo_search']) == (1, 0)


def _read_in_a_run_of_age(pg_env: Any, project: uuid.UUID, days: int) -> None:
    """Put the planted reading in a reading run that started ``days`` days ago."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        run = conn.execute(
            'INSERT INTO region_text_runs (project_id, trigger, reader, reader_version, started_at, '
            "finished_at, created_by) VALUES (%s, 'region_pass', 'ocr', '1', "
            "now() - make_interval(days => %s), now() - make_interval(days => %s), 'test') RETURNING id",
            (project, days, days),
        ).fetchone()
        assert run is not None
        conn.execute('UPDATE box_texts SET run_id = %s WHERE project_id = %s', (run[0], project))


def test_a_reading_older_than_the_retention_is_purged(pg_env: Any, planted: Any) -> None:
    project, photo_key, row = planted
    _read_in_a_run_of_age(pg_env, project, 40)
    done = asyncio.run(scoped_chunk(project, photo_key, row, 30))
    assert asyncio.run(holders(project)) == dict.fromkeys(SINKS, 0)
    assert done['box_texts_deleted'] == 1


def test_a_reading_newer_than_the_retention_stays(pg_env: Any, planted: Any) -> None:
    project, photo_key, row = planted
    _read_in_a_run_of_age(pg_env, project, 5)
    before = asyncio.run(holders(project))
    done = asyncio.run(scoped_chunk(project, photo_key, row, 30))
    assert asyncio.run(holders(project)) == before
    assert done['box_texts_deleted'] == 0
