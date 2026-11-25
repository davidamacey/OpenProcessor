"""The purge of text on an object against PostgreSQL (pending the wave run).

A library in ``raw`` holds readings in every sink: a worker's reading of a machine box (``box_texts``,
``box_state``, the fragment copy), a drawn box whose creation claim carries text, a typed reading
(``box_text_set``, one of them undone by a withdraw) and a whole-photo line on a box (``text_lines``,
``photo_search``). The mode goes to ``off`` and one purge chunk runs under the erasure guard: no sink
holds the marker afterwards and every count is zero. The claims keep their ids and every other column:
the item's state, its revisions and its boxes (but their text columns) read as before, and a second
chunk finds nothing. Synthetic marks.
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

CLAIM_COLUMNS = (
    'claim_id, project_id, at, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
    'subject_crop_id, subject_box_id, subject_bbox, subject_machine_bbox, subject_frame, '
    'withdraws_claim_id, carried_actor_kind'
)


async def chunk(
    project: uuid.UUID, photo_key: int, row: uuid.UUID, classes: tuple[str, ...] = ()
) -> dict[str, int]:
    async with async_session_factory()() as session, project_tx(session, project):
        await set_guard(session, row)
        return await purge.purge_chunk(session, project, [photo_key], classes)


async def snapshot(project: uuid.UUID) -> dict[str, Any]:
    """What a purge must leave as it was: every claim but its payload, the item's folded state (its
    revisions and pin included) and every box but its text columns."""
    async with async_session_factory()() as session, project_tx(session, project):
        claims = await session.execute(
            text(f'SELECT {CLAIM_COLUMNS} FROM claims ORDER BY claim_id')
        )
        payloads = await session.execute(
            text("SELECT claim_id, payload - 'text' AS payload FROM claims ORDER BY claim_id")
        )
        item = await session.execute(
            text("SELECT to_jsonb(s) - ARRAY['updated_at'] AS row FROM item_state s")
        )
        boxes = await session.execute(
            text(
                "SELECT (to_jsonb(b) - ARRAY['text', 'text_fold', 'text_frame', 'text_tier', "
                "'text_reader', 'text_reader_version', 'text_conf_char_min', 'text_frames', "
                "'text_frames_agree', 'text_vote_id', 'text_choice', 'text_source', "
                "'text_confidence', 'text_disagreement', 'updated_at']) AS row "
                'FROM box_state b ORDER BY b.box_id'
            )
        )
        return {
            'claims': [tuple(r) for r in claims],
            'payloads': [tuple(r) for r in payloads],
            'item': [r.row for r in item],
            'boxes': [r.row for r in boxes],
        }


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
    assert done['before_claims_text_set'] == 2
    assert done['before_claims_created_with_text'] == 1
    assert done['before_lines'] == 1
    assert done['claims_emptied'] == 3


def test_every_claim_keeps_its_id_and_every_column_but_its_text(planted: Any) -> None:
    project, photo_key, row = planted
    before = asyncio.run(snapshot(project))
    asyncio.run(chunk(project, photo_key, row))
    after = asyncio.run(snapshot(project))
    assert after['claims'] == before['claims']
    assert after['payloads'] == before['payloads']
    assert any(r[-2] is not None for r in after['claims']), 'the undone typing has no withdraw'


def test_the_item_and_its_boxes_read_as_before_but_for_their_text(planted: Any) -> None:
    project, photo_key, row = planted
    before = asyncio.run(snapshot(project))
    asyncio.run(chunk(project, photo_key, row))
    after = asyncio.run(snapshot(project))
    # region_revision counts the claims of the box layer and their withdraws, and the purge keeps every
    # claim: it never decreases, and equal is what a refold of the same claims gives.
    assert after['item'][0]['region_revision'] >= before['item'][0]['region_revision']
    assert after['item'] == before['item']
    assert after['boxes'] == before['boxes']
    moved = next(b for b in after['boxes'] if b['box_id'] == 'b8')
    assert [round(x, 2) for x in moved['bbox']] == [round(x, 2) for x in DRAWN_MOVED]


def test_a_second_chunk_finds_nothing(planted: Any) -> None:
    project, photo_key, row = planted
    asyncio.run(chunk(project, photo_key, row))
    again = asyncio.run(chunk(project, photo_key, row))
    assert {v for k, v in again.items() if k.startswith('before_')} == {0}
    assert again['box_texts_deleted'] == again['claims_emptied'] == again['lines_removed'] == 0


def test_items_outside_the_scope_keep_their_readings(planted: Any) -> None:
    project, photo_key, row = planted
    done = asyncio.run(chunk(project, photo_key, row, classes=('no such class',)))
    assert done['before_box_texts'] == 0
    assert done['box_texts_deleted'] == done['claims_emptied'] == 0
    held = asyncio.run(holders(project))
    assert all(held[sink] >= 1 for sink in SINKS), held
