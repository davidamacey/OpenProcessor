"""The purge of plate text against PostgreSQL (pending the wave run).

A library in ``raw`` holds readings in every sink: a worker's reading of a machine box (``box_texts``,
``box_state``, the fragment copy), a drawn box whose creation claim carries text, a typed reading
(``box_text_set``, one of them undone by a withdraw), and beside them a whole-photo copy-text line on a
box (``text_lines``, ``photo_search``). The mode goes to ``off`` and one purge chunk runs under the erasure
guard: no sink holds a plate marker afterwards and every count is zero, and the copy-text line is still in
``text_lines`` and in the word-search document (plan 15b). The claims keep their ids and every other column:
the item's state, its revisions and its boxes (but their text columns) read as before, and a second
chunk finds nothing. Synthetic marks.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _plate_text_world import (
    DRAWN_AT,
    DRAWN_MOVED,
    ITEM_BOX,
    SINKS,
    claim,
    copy_text_held,
    holders,
    marked_profile,
    planted,
)
from _storage_seed import photo
from sqlalchemy import text

from src.db.repos.claims import append_claims
from src.db.repos.erasure import set_guard
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import BoxCreated, ClassSet
from src.domain.claims import ClaimDraft, Subject
from src.services.curation import plate_text_purge as purge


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
                "SELECT (to_jsonb(b) - ARRAY['text', 'text_fold', 'text_key', 'text_frame', 'text_tier', "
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
    assert done['claims_emptied'] == 3


def test_the_purge_leaves_the_copy_text_line_on_the_plate_box(planted: Any) -> None:
    project, photo_key, row = planted
    assert asyncio.run(copy_text_held(project)) == {'text_lines': 1, 'photo_search': 1}
    asyncio.run(chunk(project, photo_key, row))
    assert asyncio.run(copy_text_held(project)) == {'text_lines': 1, 'photo_search': 1}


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
    assert again['box_texts_deleted'] == again['claims_emptied'] == 0


VANISHED = 'ZZ99QQ8V1'


async def plant_vanished_item(project: uuid.UUID, photo_key: int) -> str:
    """A photo with no item whose log still holds a drawn box with text and its withdraw: what is left
    when a person draws a box, undoes it and a re-detect then drops the item. Returns the crop id."""
    crop = uuid.uuid4().hex
    created = BoxCreated(
        item_bbox=ITEM_BOX, bbox=DRAWN_AT, state='accepted', text=VANISHED, region_seq=1
    )
    async with async_session_factory()() as session, project_tx(session, project):
        [created_id] = await append_claims(
            session,
            project,
            [
                claim(
                    ClaimKind.BOX_CREATED,
                    photo_key,
                    crop,
                    'b8',
                    DRAWN_AT,
                    created,
                    str(uuid.uuid4()),
                )
            ],
        )
        await append_claims(session, project, [withdraw_claim(created_id, op_id=str(uuid.uuid4()))])
    return crop


async def claims_of(project: uuid.UUID, photo_key: int) -> list[tuple[str, str | None]]:
    """The photo's claims and the withdraws of them: a withdraw names no photo of its own (its subject
    is the claim it withdraws, see ``withdraw_claim``), so it is found through ``withdraws_claim_id``."""
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await session.execute(
            text(
                "SELECT kind, payload ->> 'text' FROM claims WHERE photo_key = :photo "
                'OR withdraws_claim_id IN (SELECT claim_id FROM claims WHERE photo_key = :photo) '
                'ORDER BY claim_id'
            ),
            {'photo': photo_key},
        )
        return [tuple(r) for r in rows]


def test_the_claims_of_an_item_that_vanished_are_purged_whatever_the_class_scope(
    planted: Any, pg_env: Any
) -> None:
    project, _photo, row = planted
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        other = photo(conn, project, 'p-vanished')
    asyncio.run(plant_vanished_item(project, other))
    assert claims_of_text(project, other) == [('box_created', VANISHED), ('withdraw', None)]
    done = asyncio.run(chunk(project, other, row, classes=('car',)))
    assert done['before_claims_created_with_text'] == 1
    assert done['claims_emptied'] == 1
    assert {done[f'after_{s}'] for s in purge.rows.SINKS} == {0}
    assert claims_of_text(project, other) == [('box_created', None), ('withdraw', None)]


def claims_of_text(project: uuid.UUID, photo_key: int) -> list[tuple[str, str | None]]:
    return asyncio.run(claims_of(project, photo_key))


async def name_classes(project: uuid.UUID, photo_key: int, names: tuple[str, ...]) -> None:
    """A person labels the planted item with each class in turn: the log names every one of them."""
    async with async_session_factory()() as session, project_tx(session, project):
        crop = (await session.execute(text('SELECT crop_id FROM items LIMIT 1'))).scalar_one()
        drafts = [
            ClaimDraft(
                ActorKind.HUMAN,
                'person',
                str(uuid.uuid4()),
                ClaimKind.CLASS_SET,
                Subject(
                    SubjectKind.ITEM, photo_key=photo_key, crop_id=crop.hex, bbox=ITEM_BOX, frame=1
                ),
                ClassSet(class_name=name, label_source='human', via='bulk_accept', labeler='human'),
            )
            for name in names
        ]
        await append_claims(session, project, drafts)


async def scoped(project: uuid.UUID, photo_key: int, classes: tuple[str, ...]) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        return await purge.rows.scoped_items(session, project, [photo_key], classes)


def test_an_item_relabelled_out_of_the_marked_classes_stays_in_the_scope(planted: Any) -> None:
    project, photo_key, _row = planted
    assert asyncio.run(scoped(project, photo_key, ('bus',))) == []
    asyncio.run(name_classes(project, photo_key, ('bus', 'truck')))
    assert len(asyncio.run(scoped(project, photo_key, ('bus',)))) == 1
    assert asyncio.run(scoped(project, photo_key, ('no such class',))) == []


def test_items_outside_the_scope_keep_their_readings(planted: Any) -> None:
    project, photo_key, row = planted
    done = asyncio.run(chunk(project, photo_key, row, classes=('no such class',)))
    assert done['before_box_texts'] == 0
    assert done['box_texts_deleted'] == done['claims_emptied'] == 0
    held = asyncio.run(holders(project))
    assert all(held[sink] >= 1 for sink in SINKS), held
