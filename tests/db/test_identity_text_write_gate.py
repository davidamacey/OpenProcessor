"""In ``off`` no text column is written; in ``raw`` it is (sinks S1 to S4; pending the wave run).

A worker's write through ``apply`` for a profile that marks its regions as text on an object: with no
policy row (reads as ``off``) the reading reaches neither ``box_texts``, ``box_state`` nor the
fragment copy; after the policy is set to ``raw`` the same write stores it everywhere. Synthetic marks.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo
from sqlalchemy import text

from src.db.repos import config as config_repo
from src.db.repos.identity_text_policies import put_policy
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]

BOX = (0.2, 0.2, 0.4, 0.4)
MARK = 'ZZ99QQ88'


@pytest.fixture
def marked_profile(world: uuid.UUID) -> None:
    async def activate() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            doc = await config_repo.save_config(
                session,
                project_id=world,
                kind='region_profile',
                name='marked',
                body={
                    'identity_text': True,
                    'text_reader': 'ocr',
                    'text_uppercase': True,
                    'text_charset': '[A-Z0-9]',
                    'text_len_min': 2,
                    'text_len_max': 10,
                },
                expected_revision=None,
            )
            await config_repo.activate(
                session,
                project_id=world,
                axis='detection_profile',
                config_id=doc.id,
                revision=doc.revision,
                expected_active=None,
            )

    asyncio.run(activate())


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return world, item_key, det, reader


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
        'search_copy': 'SELECT count(*) FROM txt.fragment_items(:m, 10)',
    }
    async with async_session_factory()() as session, project_tx(session, project):
        return {
            name: int((await session.execute(text(q), {'m': MARK})).scalar_one())
            for name, q in sql.items()
        }


async def set_mode(project: uuid.UUID, mode: str) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_policy(
            session, project, mode=mode, raw_retention_days=None, expected_revision=0, by='test'
        )


def test_in_off_no_text_column_is_written(seeded: Any) -> None:
    project, item_key, det, reader = seeded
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
