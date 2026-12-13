"""The region stage's write against a real PostgreSQL (pending the wave run).

A worker write over an item a person already drew a box on: the person's box and its claim survive,
the machine box keeps its id by overlap, ``items.region_seq`` and the item's ``region_revision`` grow, and
``box_seq`` never goes down. The plan tests (rule 9 of the lane rules, pattern ``test_events_cursor.py``)
read the plans of the statements ``prepare_region_write`` runs: the stored boxes by ``uq_region_boxes_item_box``
and the claims by item; the gate runs them at the chapter's size (``ANALYZE`` first).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import NEIGHBOUR_PHOTOS, boxes, detections_and_results, library, neighbour
from _research_seed import make_project
from _storage_seed import analyser, detection, item, photo
from fixtures.job_rows import insert_row
from fixtures.seed_cache import Seed, seed_handle
from psycopg.types.json import Jsonb
from sqlalchemy import text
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


async def _person_draws(
    session: Any, project: uuid.UUID, photo_key: int, item_key: int, crop_hex: str
) -> None:
    """The person's box ``b9`` (a ``box_created`` claim, folded), in the caller's transaction."""
    subject = Subject(
        SubjectKind.BOX, photo_key=photo_key, crop_id=crop_hex, box_id='b9', bbox=PERSON, frame=1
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


async def _worker_writes(
    session: Any, project: uuid.UUID, item_key: int, analyser_id: int, box: Box4
) -> None:
    prepared = await prepare_region_write(
        session, [RegionItemResult(item_key, analyser_id, [NewBox(box, 'proposed')])]
    )
    await apply(
        session,
        project,
        results=prepared.writes,
        item_keys=prepared.item_keys,
        context=await fold_context(session, project),
    )


def _crop_hex(pg: Any, item_key: int) -> str:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT crop_id FROM items WHERE item_key = %s', (item_key,)).fetchone()
    assert row is not None
    return str(row[0].hex)


@pytest.mark.asyncio
async def test_a_box_edit_committed_between_the_workers_read_and_its_write_survives(
    seeded: Any,
) -> None:
    """Two interleaved transactions: the worker's transaction has read the item (its poll) when the
    person's box edit commits in another; the worker then writes. Nothing the worker read is
    re-checked by a lock rule: the write replaces machine boxes only, so the person's box and its
    claim are still there and the revision moved."""
    pg, project, photo_key, item_key, det = seeded
    await _write(project, item_key, det, MACHINE)
    before = _state(pg, item_key)

    async with async_session_factory()() as worker, project_tx(worker, project):
        # the worker's read: the item as the person had not yet edited it
        await worker.execute(
            text('SELECT region_seq FROM items WHERE item_key = :k'), {'k': item_key}
        )
        async with async_session_factory()() as person, project_tx(person, project):
            await _person_draws(person, project, photo_key, item_key, _crop_hex(pg, item_key))
        mid = _state(pg, item_key)
        assert 'b9' in mid['boxes'], 'the person committed before the worker wrote'
        await _worker_writes(worker, project, item_key, det, (0.21, 0.2, 0.41, 0.4))
    after = _state(pg, item_key)

    assert 'b9' in after['boxes']
    assert after['claims'] == mid['claims'] == before['claims'] + 1
    assert after['region_seq'] == before['region_seq'] + 1
    assert after['region_revision'] > mid['region_revision']


@pytest.mark.asyncio
async def test_a_worker_write_waits_for_the_item_lock_of_a_box_edit_in_flight(seeded: Any) -> None:
    """The person's transaction holds the item (it folded its claim) and has not committed; the
    worker's write for the same item blocks on the item lock (rank 6), then runs after the commit
    over the person's committed box. Two writers of one item serialise, neither loses its write."""
    pg, project, photo_key, item_key, det = seeded
    await _write(project, item_key, det, MACHINE)
    before = _state(pg, item_key)

    async with async_session_factory()() as person, project_tx(person, project):
        await _person_draws(person, project, photo_key, item_key, _crop_hex(pg, item_key))

        async def worker() -> None:
            async with async_session_factory()() as session, project_tx(session, project):
                await _worker_writes(session, project, item_key, det, (0.21, 0.2, 0.41, 0.4))

        task = asyncio.create_task(worker())
        done, _pending = await asyncio.wait({task}, timeout=1.0)
        assert not done, 'the worker must wait for the person transaction that holds the item'
        assert 'b9' not in _state(pg, item_key)['boxes'], 'the person has not committed yet'
    await asyncio.wait_for(task, timeout=30)
    after = _state(pg, item_key)

    assert 'b9' in after['boxes']
    assert after['claims'] == before['claims'] + 1
    assert after['region_seq'] == before['region_seq'] + 1
    assert after['region_revision'] > before['region_revision']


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
        await _person_draws(session, project, photo_key, item_key, crop.hex)
    before = _state(pg, item_key)

    second = await _write(project, item_key, det, (0.21, 0.2, 0.41, 0.4))
    after = _state(pg, item_key)

    assert list(second[item_key]) == [machine_id]
    assert 'b9' in after['boxes']
    assert after['claims'] == before['claims']
    assert after['region_seq'] == before['region_seq'] + 1
    assert after['region_revision'] > before['region_revision']
    assert after['box_seq'] >= before['box_seq']


POLL_LARGE_TABLES = (
    'photos',
    'items',
    'item_state',
    'item_region_results',
    'detections',
    'region_boxes',
    'job_items',
)
"""The tables that hold a row per item or a batch of them. ``project_classes`` (a project's classes)
and ``jobs`` (its job history) hold a handful of rows, so a sequential scan of one is the right plan."""
POLL_JOB_ITEMS_EVERY = 5
FINISHED_JOBS = 300


def _seed_poll(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'poll-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = detections_and_results(conn, project)
    neighbour(conn, results=True, photos=NEIGHBOUR_PHOTOS)
    boxes(conn, project, det)
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, '
        "started_at, finished_at) SELECT %s, CASE WHEN n %% 3 = 0 THEN 'assist_run' ELSE 'noop' END, "
        "'jobs', 'completed', interval '1 hour', 'test', now() - n * interval '1 hour', now() "
        'FROM generate_series(1, %s) n',
        (project, FINISHED_JOBS),
    )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed_poll,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'region_boxes',
        'box_state',
        'jobs',
    ),
)


@pytest.fixture(scope='module')
def poll_project(pg: Any) -> uuid.UUID:
    """A project at the size a library holds with a backlog of pending region results, a box on each
    item, a running assist job holding a fifth of the items and the project's finished jobs, another
    project's rows beside them; analysed, no planner option set."""
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    job = insert_row(pg, project, 'running', 'assist_run', started_at=dt.datetime.now(dt.UTC))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO job_items (job_id, position, item_id) SELECT %s, row_number() OVER (ORDER BY '
            "item_key), replace(crop_id::text, '-', '') FROM items WHERE project_id = %s "
            'AND item_key %% %s = 0',
            (job, project, POLL_JOB_ITEMS_EVERY),
        )
        conn.execute('ANALYZE jobs, job_items')
    return project


@pytest.mark.parametrize('parents', [(), ('car',)])
def test_the_worker_poll_reads_the_pending_index(
    pg: Any, poll_project: uuid.UUID, parents: tuple[str, ...]
) -> None:
    """The poll (15b row 49) reads ``ix_item_region_results_pending`` in key order and the stored
    boxes by ``uq_region_boxes_item_box``; no sequential scan of a table that holds a project's rows
    (the plan of a project at library size, ``ANALYZE`` run, no planner option set)."""
    statement = pending_region_statement(
        poll_project, limit=64, busy=['0' * 32], parent_classes=parents
    )
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        rows = app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params).fetchall()
    plan = '\n'.join(r[0] for r in rows)
    assert 'ix_item_region_results_pending' in plan, plan
    assert 'uq_region_boxes_item_box' in plan, plan
    # the item's job by the unique (job_id, item_id) key (an assist job holds a fifth of the items, so
    # the planner reads the job of an item through it), the job itself by its primary key
    assert 'uq_job_items_job_id_item_id' in plan, plan
    assert 'pk_jobs' in plan, plan
    for table in POLL_LARGE_TABLES:
        assert f'Seq Scan on {table}' not in plan, plan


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


async def _pending_with_job(
    seeded: Any, *, job_status: str = 'running', kind: str = 'assist_run', written: str = '-1 hour'
) -> uuid.UUID:
    """The seeded item pending, held by a job of ``kind`` in ``job_status`` that started 10 minutes
    ago with ``verify = 'none'``; its last region write is ``written`` relative to now."""
    pg, project, _photo_key, item_key, det = seeded
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, '
            "detected_at) VALUES (%s, %s, %s, 'pending_detection', now() + %s::interval)",
            (item_key, project, det, written),
        )
        crop = conn.execute('SELECT crop_id FROM items WHERE item_key = %s', (item_key,)).fetchone()
        assert crop is not None
    started = None if job_status == 'queued' else dt.datetime.now(dt.UTC) - dt.timedelta(minutes=10)
    job = insert_row(
        pg, project, job_status, kind, params=Jsonb({'verify': 'none'}), started_at=started
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO job_items (job_id, position, item_id) VALUES (%s, 0, %s)',
            (job, crop[0].hex),
        )
    async with async_session_factory()() as session, project_tx(session, project):
        await apply(
            session, project, item_keys=[item_key], context=await fold_context(session, project)
        )
    return project


async def _run_verify_polled(project: uuid.UUID) -> str | None:
    async with async_session_factory()() as session, project_tx(session, project):
        [found] = await pending_region_items(session, project, limit=10)
    return found.run_verify


@pytest.mark.asyncio
@pytest.mark.parametrize('job_status', ['running', 'paused', 'cancelling'])
async def test_the_poll_carries_the_verify_of_a_live_assist_job_holding_the_item(
    seeded: Any, job_status: str
) -> None:
    project = await _pending_with_job(seeded, job_status=job_status)

    assert await _run_verify_polled(project) == 'none'


@pytest.mark.asyncio
async def test_a_queued_job_has_requeued_nothing_so_it_carries_no_choice(seeded: Any) -> None:
    project = await _pending_with_job(seeded, job_status='queued')

    assert await _run_verify_polled(project) is None


@pytest.mark.asyncio
async def test_a_region_write_after_the_jobs_start_spends_the_choice(seeded: Any) -> None:
    project = await _pending_with_job(seeded, written='+1 minute')

    assert await _run_verify_polled(project) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('job_status', 'kind'),
    [('completed', 'assist_run'), ('failed', 'assist_run'), ('running', 'noop')],
)
async def test_a_finished_job_or_another_kind_carries_no_choice(
    seeded: Any, job_status: str, kind: str
) -> None:
    project = await _pending_with_job(seeded, job_status=job_status, kind=kind)

    assert await _run_verify_polled(project) is None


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
