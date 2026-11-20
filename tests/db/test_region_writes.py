"""The region stage's write against a real PostgreSQL (pending the wave run).

A worker write over an item a person already drew a box on: the person's box and its claim survive,
the machine box keeps its id by overlap, ``items.region_seq`` and the item's ``region_revision`` grow, and
``box_seq`` never goes down. The plan tests (rule 9 of the lane rules, pattern ``test_events_cursor.py``)
read the plans of the statements ``prepare_region_write`` runs: the stored boxes by ``uq_region_boxes_item_box``
and the claims by item; the gate runs them at the chapter's size (``ANALYZE`` first).
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo
from sqlalchemy.dialects import postgresql

from src.db.repos.claims import append_claims
from src.db.repos.region_results import (
    NewBox,
    RegionItemResult,
    pending_region_items,
    pending_region_statement,
    prepare_region_write,
)
from src.db.repos.vectors import box_keys_of_items
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import Box4, BoxCreated
from src.domain.claims import ClaimDraft, Subject
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ITEM_BOX = (0.1, 0.1, 0.9, 0.9)
MACHINE = (0.2, 0.2, 0.4, 0.4)
PERSON = (0.6, 0.6, 0.8, 0.8)


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[Any, uuid.UUID, int, int, int]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return pg_env, world, photo_key, item_key, det


async def _write(
    project: uuid.UUID, item_key: int, analyser_id: int, box: Box4
) -> dict[int, dict[str, int]]:
    """One worker write; the box ids of the item afterwards, by item key."""
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session,
            [RegionItemResult(item_key, analyser_id, [NewBox(box, 'proposed')])],
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )
        keys = await box_keys_of_items(session, prepared.item_keys)
    return {item_key: {box_id: key for (_item, box_id), key in keys.items()}}


@pytest.mark.asyncio
async def test_a_worker_write_keeps_the_persons_box_and_grows_the_revision(seeded: Any) -> None:
    pg, project, photo_key, item_key, det = seeded
    first = await _write(project, item_key, det, MACHINE)
    [(machine_id, _key)] = first[item_key].items()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        crop = conn.execute(
            'SELECT crop_id FROM items WHERE item_key = %s', (item_key,)
        ).fetchall()[0][0]
    async with async_session_factory()() as session, project_tx(session, project):
        subject = Subject(
            SubjectKind.BOX,
            photo_key=photo_key,
            crop_id=crop.hex,
            box_id='b9',
            bbox=PERSON,
            frame=1,
        )
        payload = BoxCreated(item_bbox=ITEM_BOX, bbox=PERSON, state='accepted', region_seq=1)
        await append_claims(
            session,
            project,
            [ClaimDraft(ActorKind.HUMAN, 'person', None, ClaimKind.BOX_CREATED, subject, payload)],
        )
        await apply(
            session, project, item_keys=[item_key], context=await fold_context(session, project)
        )
    before = _state(pg, item_key)

    second = await _write(project, item_key, det, (0.21, 0.2, 0.41, 0.4))
    after = _state(pg, item_key)

    assert list(second[item_key]) == [machine_id]
    assert 'b9' in after['boxes']
    assert after['claims'] == before['claims']
    assert after['region_seq'] == before['region_seq'] + 1
    assert after['region_revision'] > before['region_revision']
    assert after['box_seq'] >= before['box_seq']


@pytest.mark.parametrize('parents', [(), ('car',)])
def test_the_worker_poll_reads_the_pending_index(seeded: Any, parents: tuple[str, ...]) -> None:
    """The poll (15b row 49) reads ``ix_item_region_results_pending`` in key order and the stored
    boxes by ``uq_region_boxes_item_box``; no sequential scan (``ANALYZE`` first, as the gate does
    at the chapter's size)."""
    pg, project, _photo, _item, _det = seeded
    statement = pending_region_statement(project, limit=64, busy=['0' * 32], parent_classes=parents)
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        rows = conn.execute('EXPLAIN ' + str(compiled), compiled.params).fetchall()
    plan = '\n'.join(r[0] for r in rows)
    assert 'ix_item_region_results_pending' in plan, plan
    assert 'uq_region_boxes_item_box' in plan, plan
    assert 'Seq Scan' not in plan, plan


@pytest.mark.asyncio
async def test_the_poll_skips_items_outside_the_profiles_parent_classes(seeded: Any) -> None:
    """An item seeded under an earlier scope stays out of the poll: only a proposal (or class) name
    in the parents, whatever its case, is polled."""
    pg, project, photo_key, item_key, det = seeded
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = item(conn, project, photo_key, 'i1')
        detection(conn, project, photo_key, other, det)
        for key, name in ((item_key, 'CAR'), (other, 'person')):
            conn.execute(
                'UPDATE detections SET proposal_name = %s WHERE item_key = %s', (name, key)
            )
            conn.execute(
                'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
                "VALUES (%s, %s, %s, 'pending_detection')",
                (key, project, det),
            )
    async with async_session_factory()() as session, project_tx(session, project):
        await apply(  # the poll joins item_state: fold the two items
            session,
            project,
            item_keys=[item_key, other],
            context=await fold_context(session, project),
        )

    async def polled(parents: tuple[str, ...]) -> set[int]:
        async with async_session_factory()() as session, project_tx(session, project):
            found = await pending_region_items(session, project, limit=10, parent_classes=parents)
        return {p.item_key for p in found}

    assert await polled(('car',)) == {item_key}
    assert await polled(()) == {item_key, other}


def _state(pg: Any, item_key: int) -> dict[str, Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seq = conn.execute(
            'SELECT box_seq, region_seq FROM items WHERE item_key = %s', (item_key,)
        ).fetchall()[0]
        revision = conn.execute(
            'SELECT region_revision FROM item_state WHERE item_key = %s', (item_key,)
        ).fetchall()[0][0]
        boxes = [
            r[0]
            for r in conn.execute('SELECT box_id FROM box_state WHERE item_key = %s', (item_key,))
        ]
        claims = conn.execute(
            'SELECT count(*) FROM claims WHERE subject_crop_id = '
            '(SELECT crop_id FROM items WHERE item_key = %s)',
            (item_key,),
        ).fetchall()[0][0]
    return {
        'box_seq': seq[0],
        'region_seq': seq[1],
        'region_revision': revision,
        'boxes': boxes,
        'claims': claims,
    }
