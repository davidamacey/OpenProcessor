"""In ``off`` no text column is written; in ``raw`` or with no row it is (sinks S1 to S4; pending the wave run).

A worker's write through ``apply`` for a profile that marks its regions as plate text: with the
policy row ``off`` the reading reaches neither ``box_texts``, ``box_state`` nor the fragment copy; with
no row (reads as ``raw``, the default) or the row ``raw`` the same write stores it everywhere.
Synthetic marks.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _plate_text_world import marked_profile, seed_item, set_mode
from sqlalchemy import text

from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.domain.region_text import lookalike_key
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]

BOX = (0.2, 0.2, 0.4, 0.4)
MARK = 'ZZ99QQ88'
__all__ = ['marked_profile']


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int]:
    project, item_key, det, reader, _photo = seed_item(pg_env, world)
    return project, item_key, det, reader


async def write_reading(project: uuid.UUID, item_key: int, det: int, reader: int) -> None:
    texts = [{'reader': 'ocr', 'analyser_id': reader, 'text': MARK, 'confidence': 0.9}]
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session, [RegionItemResult(item_key, det, [NewBox(BOX, 'accepted', texts=texts)])]
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


async def holders(project: uuid.UUID) -> dict[str, int]:
    """Rows that hold the marker, per sink."""
    sql = {
        'box_texts': "SELECT count(*) FROM box_texts WHERE text LIKE '%' || :m || '%'",
        'box_state': "SELECT count(*) FROM box_state WHERE text LIKE '%' || :m || '%' "
        "OR text_fold LIKE '%' || :m || '%'",
        'search_copy': 'SELECT count(*) FROM txt.fragment_items(:k, 10)',  # the copy holds look-alike keys
    }
    async with async_session_factory()() as session, project_tx(session, project):
        return {
            name: int(
                (await session.execute(text(q), {'m': MARK, 'k': lookalike_key(MARK)})).scalar_one()
            )
            for name, q in sql.items()
        }


def test_in_off_no_text_column_is_written(seeded: Any) -> None:
    project, item_key, det, reader = seeded
    asyncio.run(set_mode(project, 'off'))
    asyncio.run(write_reading(project, item_key, det, reader))
    assert asyncio.run(holders(project)) == {'box_texts': 0, 'box_state': 0, 'search_copy': 0}


def test_in_raw_the_same_write_is_stored_in_every_text_column(seeded: Any) -> None:
    project, item_key, det, reader = seeded
    asyncio.run(set_mode(project, 'raw'))
    asyncio.run(write_reading(project, item_key, det, reader))
    stored = asyncio.run(holders(project))
    assert stored['box_texts'] == 1
    assert stored['box_state'] == 1
    assert stored['search_copy'] == 1


def test_with_no_policy_row_the_reading_is_stored_by_default(seeded: Any) -> None:
    project, item_key, det, reader = seeded
    asyncio.run(write_reading(project, item_key, det, reader))
    stored = asyncio.run(holders(project))
    assert (stored['box_texts'], stored['box_state'], stored['search_copy']) == (1, 1, 1)
