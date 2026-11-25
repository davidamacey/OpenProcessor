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

import psycopg
import pytest
from _identity_text_world import marked_profile, seed_item, set_mode
from sqlalchemy import text

from src.db.repos.claims import append_claims
from src.db.repos.erasure import set_guard
from src.db.repos.identity_text_policies import put_policy
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import BoxCreated, BoxMoved, BoxTextSet
from src.domain.claims import ClaimDraft, Subject
from src.services.curation import identity_text_purge as purge
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]
__all__ = ['marked_profile']

STEM = 'ZZ99QQ8'
READ, DRAWN, TYPED, LINE = (f'{STEM}{n}' for n in '1234')
ITEM_BOX = (0.1, 0.1, 0.9, 0.9)
MACHINE = (0.2, 0.2, 0.4, 0.4)
DRAWN_AT = (0.6, 0.6, 0.8, 0.8)
DRAWN_MOVED = (0.5, 0.5, 0.7, 0.7)
TYPED_AT = (0.6, 0.1, 0.8, 0.3)
LINE_BOX = [0.22, 0.22, 0.38, 0.30]


@pytest.fixture
def planted(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, uuid.UUID]:
    """Everything in ``raw``; returns ``(project, photo_key, erasure row)`` with the mode at ``off``."""
    project, item_key, det, reader, photo_key = seed_item(pg_env, world)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        crop = conn.execute('SELECT crop_id FROM items WHERE item_key = %s', (item_key,)).fetchone()
        assert crop is not None
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            'VALUES (%s, %s, %s, 0, %s, %s::real[])',
            (project, photo_key, reader, LINE, LINE_BOX),
        )
        conn.execute(
            "INSERT INTO photo_search (photo_key, project_id, doc) VALUES (%s, %s, to_tsvector('simple', %s))",
            (photo_key, project, LINE),
        )
        row = conn.execute(
            'INSERT INTO erasure_jobs (project_id, subject_kind, state) '
            "VALUES (%s, 'identity_text', 'running') RETURNING id",
            (project,),
        ).fetchone()
        assert row is not None
    asyncio.run(set_mode(project, 'raw'))
    asyncio.run(plant(project, photo_key, item_key, det, reader, crop[0].hex))
    asyncio.run(to_off(project))
    return project, photo_key, row[0]


def claim(kind: ClaimKind, photo_key: int, crop: str, box_id: str, box: Any, payload: Any) -> Any:
    subject = Subject(
        SubjectKind.BOX, photo_key=photo_key, crop_id=crop, box_id=box_id, bbox=box, frame=1
    )
    return ClaimDraft(ActorKind.HUMAN, 'person', None, kind, subject, payload)


async def plant(
    project: uuid.UUID, photo_key: int, item_key: int, det: int, reader: int, crop: str
) -> None:
    texts = [{'reader': 'ocr', 'analyser_id': reader, 'text': READ, 'confidence': 0.9}]
    created = BoxCreated(
        item_bbox=ITEM_BOX, bbox=DRAWN_AT, state='accepted', text=DRAWN, region_seq=1
    )
    blank = BoxCreated(item_bbox=ITEM_BOX, bbox=TYPED_AT, state='accepted', region_seq=1)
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
        await append_claims(
            session,
            project,
            [
                claim(ClaimKind.BOX_CREATED, photo_key, crop, 'b8', DRAWN_AT, created),
                claim(ClaimKind.BOX_CREATED, photo_key, crop, 'b7', TYPED_AT, blank),
                claim(
                    ClaimKind.BOX_TEXT_SET,
                    photo_key,
                    crop,
                    'b7',
                    TYPED_AT,
                    BoxTextSet(item_bbox=ITEM_BOX, text=TYPED, region_seq=1),
                ),
                claim(
                    ClaimKind.BOX_MOVED,
                    photo_key,
                    crop,
                    'b8',
                    DRAWN_AT,
                    BoxMoved(item_bbox=ITEM_BOX, bbox=DRAWN_MOVED, region_seq=1),
                ),
            ],
        )
        await apply(
            session, project, item_keys=[item_key], context=await fold_context(session, project)
        )


async def to_off(project: uuid.UUID) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_policy(
            session, project, mode='off', raw_retention_days=None, expected_revision=1, by='test'
        )


SQL = {
    'box_texts': "SELECT count(*) FROM box_texts WHERE text LIKE '%' || :m || '%'",
    'box_state': "SELECT count(*) FROM box_state WHERE text LIKE '%' || :m || '%' "
    "OR text_fold LIKE '%' || :m || '%'",
    'claims': "SELECT count(*) FROM claims WHERE payload::text LIKE '%' || :m || '%'",
    'text_lines': "SELECT count(*) FROM text_lines WHERE text LIKE '%' || :m || '%'",
    'photo_search': "SELECT count(*) FROM photo_search WHERE upper(doc::text) LIKE '%' || :m || '%'",
    'search_copy': 'SELECT count(*) FROM txt.fragment_items(:m, 10)',
}


async def holders(project: uuid.UUID) -> dict[str, int]:
    async with async_session_factory()() as session, project_tx(session, project):
        return {
            name: int((await session.execute(text(q), {'m': STEM})).scalar_one())
            for name, q in SQL.items()
        }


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
    assert all(held[sink] >= 1 for sink in SQL if sink != 'search_copy'), held
    assert held['search_copy'] >= 1


def test_one_chunk_leaves_no_sink_holding_the_marker_and_counts_zero_after(planted: Any) -> None:
    project, photo_key, row = planted
    done = asyncio.run(chunk(project, photo_key, row))
    assert asyncio.run(holders(project)) == dict.fromkeys(SQL, 0)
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
