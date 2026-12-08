"""The text re-read reads stored boxes and writes only readings (pending the wave run: needs PostgreSQL 18).

One item holds: a machine box the region stage stored (accepted, no text), a second machine box with
a reading a person typed, and a box a person drew (a claim, no stored row). The item's region set is
validated by a person, so the set is locked. ``readable_boxes_page`` finds the first box only and
counts the other two; a reading written through ``apply`` reaches ``box_state`` as an ``ocr`` text
and moves nothing else; ``boxes_unchanged`` drops a box a person typed meanwhile; and in ``off`` the
gate inside ``apply`` stores nothing. Synthetic marks only.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _identity_text_world import ITEM_BOX, MACHINE, claim, marked_profile, seed_item, set_mode
from sqlalchemy import text

from src.db.queries.item_filter import FilterSql
from src.db.repos.claims import append_claims
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.repos.region_text_reread import boxes_unchanged, readable_boxes_page
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import BoxCreated, BoxTextSet
from src.domain.region_text import ocr_reading_row
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]
__all__ = ['marked_profile']

SECOND = (0.5, 0.5, 0.7, 0.7)
DRAWN = (0.6, 0.1, 0.8, 0.3)
READ = 'ZZ99QQ88'
TYPED = 'ZZ99QQ77'
EVERYTHING = FilterSql('', {})
_BOXES = (
    'SELECT box_id, box_key, state, bbox::text AS bbox, text, text_source FROM box_state '
    'WHERE item_key = :k ORDER BY ordinal'
)
_UNTOUCHED = (
    'SELECT (SELECT count(*) FROM claims WHERE project_id = :p) AS claims, '
    '(SELECT count(*) FROM region_boxes WHERE item_key = :k) AS region_boxes, '
    '(SELECT count(*) FROM item_region_results WHERE item_key = :k) AS results, '
    '(SELECT region_status FROM item_state WHERE item_key = :k) AS status'
)


@pytest.fixture
def library(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, dict[str, str]]:
    """``(project, item_key, analyser id of the reader, box ids by role)`` in ``raw``."""
    project, item_key, det, reader, photo_key = seed_item(pg_env, world)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT crop_id FROM items WHERE item_key = %s', (item_key,)).fetchone()
        assert row is not None
    asyncio.run(set_mode(project, 'raw'))
    roles = asyncio.run(_plant(project, item_key, det, photo_key, row[0].hex))
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE item_state SET region_validated = true, region_verifier = 'human' "
            'WHERE item_key = %s',
            (item_key,),
        )
    return project, item_key, reader, roles


async def _plant(
    project: uuid.UUID, item_key: int, det: int, photo_key: int, crop: str
) -> dict[str, str]:
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session,
            [
                RegionItemResult(
                    item_key, det, [NewBox(MACHINE, 'accepted'), NewBox(SECOND, 'accepted')]
                )
            ],
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )
        machine, second = [r.box_id for r in await _rows(session, item_key)]
        drawn = BoxCreated(item_bbox=ITEM_BOX, bbox=DRAWN, state='accepted', region_seq=1)
        typed = BoxTextSet(item_bbox=ITEM_BOX, text=TYPED, region_seq=1)
        await append_claims(
            session,
            project,
            [
                claim(ClaimKind.BOX_CREATED, photo_key, crop, 'b9', DRAWN, drawn),
                claim(ClaimKind.BOX_TEXT_SET, photo_key, crop, second, SECOND, typed),
            ],
        )
        await apply(
            session, project, item_keys=[item_key], context=await fold_context(session, project)
        )
    return {'machine': machine, 'typed': second, 'drawn': 'b9'}


async def _rows(session: Any, item_key: int) -> list[Any]:
    return list((await session.execute(text(_BOXES), {'k': item_key})).all())


async def _page(project: uuid.UUID) -> Any:
    async with async_session_factory()() as session, project_tx(session, project):
        return await readable_boxes_page(session, project, EVERYTHING, after=0)


async def _write(project: uuid.UUID, item_key: int, reader: int, box_id: str) -> None:
    row = ocr_reading_row(
        row_reader='ocr',
        text=READ,
        text_raw=READ,
        text_frame=READ,
        confidence=0.9,
        conf_char_min=0.8,
        tier='confident',
        reader='reader',
        reader_version='1',
        run_id=None,
    )
    del row['analyser']
    async with async_session_factory()() as session, project_tx(session, project):
        await apply(
            session,
            project,
            results=[
                ResultWrite(
                    'box_texts',
                    [{'item_key': item_key, 'box_id': box_id, 'analyser_id': reader, **row}],
                )
            ],
            item_keys=[item_key],
            context=await fold_context(session, project),
        )


async def _state(project: uuid.UUID, item_key: int) -> tuple[list[Any], Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        boxes = await _rows(session, item_key)
        kept = (await session.execute(text(_UNTOUCHED), {'p': project, 'k': item_key})).one()
    return boxes, kept


def test_only_the_stored_untyped_box_of_a_locked_set_is_readable(library: Any) -> None:
    project, item_key, _reader, roles = library
    page = asyncio.run(_page(project))
    [item] = page.items
    assert [b.box_id for b in item.boxes] == [roles['machine']]
    assert (page.typed_skipped, page.claim_only, page.seen) == (1, 1, 1)
    assert page.last_key == item_key


def test_a_reading_reaches_the_box_text_and_moves_nothing_else(library: Any) -> None:
    project, item_key, reader, roles = library
    before = asyncio.run(_state(project, item_key))

    asyncio.run(_write(project, item_key, reader, roles['machine']))

    boxes, kept = asyncio.run(_state(project, item_key))
    old_boxes, old_kept = before
    by_id = {b.box_id: b for b in boxes}
    old_by_id = {b.box_id: b for b in old_boxes}
    read = by_id[roles['machine']]
    assert (read.text, read.text_source) == (READ, 'ocr')
    for role in ('typed', 'drawn'):
        assert (by_id[roles[role]].text, by_id[roles[role]].text_source) == (
            old_by_id[roles[role]].text,
            old_by_id[roles[role]].text_source,
        )
    assert (read.bbox, read.state) == (
        old_by_id[roles['machine']].bbox,
        old_by_id[roles['machine']].state,
    )
    assert tuple(kept) == tuple(old_kept)
    assert by_id[roles['typed']].text == TYPED


async def _unchanged(
    project: uuid.UUID, item_key: int, box_id: str, typed_meanwhile: bool
) -> set[Any]:
    page = await _page(project)
    [item] = page.items
    if typed_meanwhile:
        async with async_session_factory()() as session, project_tx(session, project):
            await session.execute(
                text(
                    "UPDATE box_state SET text_source = 'human' WHERE item_key = :k AND box_id = :b"
                ),
                {'k': item_key, 'b': box_id},
            )
    async with async_session_factory()() as session, project_tx(session, project):
        return await boxes_unchanged(session, item.boxes)


def test_a_box_that_is_still_what_was_read_is_kept_and_a_typed_one_is_dropped(library: Any) -> None:
    project, item_key, _reader, roles = library
    assert asyncio.run(_unchanged(project, item_key, roles['machine'], False)) == {
        (item_key, roles['machine'])
    }
    assert asyncio.run(_unchanged(project, item_key, roles['machine'], True)) == set()


def test_in_off_a_reading_is_stored_nowhere(pg_env: Any, world: uuid.UUID) -> None:
    project, item_key, det, reader, _photo = seed_item(pg_env, world)
    asyncio.run(set_mode(project, 'off'))

    async def go() -> list[Any]:
        async with async_session_factory()() as session, project_tx(session, project):
            prepared = await prepare_region_write(
                session, [RegionItemResult(item_key, det, [NewBox(MACHINE, 'accepted')])]
            )
            await apply(
                session,
                project,
                results=prepared.writes,
                item_keys=prepared.item_keys,
                context=await fold_context(session, project),
            )
            [box] = await _rows(session, item_key)
        await _write(project, item_key, reader, box.box_id)
        async with async_session_factory()() as session, project_tx(session, project):
            return list((await session.execute(text('SELECT text FROM box_texts'))).all())

    assert asyncio.run(go()) == []
