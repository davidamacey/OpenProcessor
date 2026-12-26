"""The repair of class renames made before former names were recorded, against a real PostgreSQL
(pending the wave run): what it records and refuses, resume, the tick that reads again and queues the
rebuilds, the job that marks them read, and the plans of its statements."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _plan_seed import library, neighbour
from _research_seed import make_project
from _site_plan import captured, check, explain_sql

from src.config.database import DatabaseSettings
from src.db.repos import class_former_names, class_rename_repair as repair, state
from src.db.schema_upgrade import owner_connection
from src.db.session import async_session_factory, project_tx
from src.domain import job_states
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.classes import rename_repair
from src.services.jobs import service as jobs_service
from src.services.periodic import class_rename_repair as tick
from src.services.record import rebuild
from src.services.record.apply import FoldContext
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

pytestmark = [pytest.mark.db]

CONTEXT = FoldContext(FoldSettings('primary', DEFAULT_PRECEDENCE), lambda _readings: None)
TO_REBUILD = 'ix_project_class_former_names_to_rebuild'
AUTOMOBILE, TRUCK, NEW_CAR, VAN, LORRY = 1, 2, 9, 3, 4
CLASSES = (
    (AUTOMOBILE, 'automobile', None),  # renamed from car
    (TRUCK, 'truck', None),
    (NEW_CAR, 'car', None),  # added after the rename, under the old name
    (VAN, 'van', TRUCK),  # merged into truck
    (LORRY, 'lorry', None),  # renamed from wagon, known from a combined reply only
)


@contextlib.asynccontextmanager
async def _session(project: uuid.UUID) -> AsyncIterator[Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        yield session


class World:
    def __init__(self, project: uuid.UUID, items: dict[str, tuple[int, int]]) -> None:
        self.project, self.items = project, items


def _claim(conn: Any, project: uuid.UUID, photo: int, item: str, name: str, hint: int) -> None:
    payload = {
        'class_name': name,
        'class_id_hint': hint,
        'label_source': 'human',
        'via': 'single',
        'labeler': 'human',
    }
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
        'subject_crop_id, subject_bbox, subject_frame, payload) VALUES (%s, %s, %s, %s, %s, %s, %s, '
        '%s, %s::real[], 1, %s)',
        (project, 'human', 'api', seed.wire(project, f'op-{item}'), 'class_set', 'item', photo,
         seed.wire(project, item), seed.BOX, json.dumps(payload)),
    )  # fmt: skip


def _opinion(
    conn: Any, project: uuid.UUID, item_key: int, det: int, name: str, hint: int, via: str | None
) -> None:
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, class_name, '
        "class_id_hint, via, outcome) VALUES (%s, %s, 'vlm', %s, %s, %s, %s, 'matched')",
        (item_key, project, det, name, hint, via),
    )


def _build(conn: Any) -> World:
    project = make_project(conn, f'p{uuid.uuid4().hex[:8]}')
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 10)', (project,)
    )
    for class_id, name, merged_into in sorted(CLASSES, key=lambda c: c[2] is not None):
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key, merged_into, '
            'deprecated) VALUES (%s, %s, %s, %s, %s, %s)',
            (project, class_id, name, name, merged_into, merged_into is not None),
        )
    det = seed.analyser(conn, name='primary')
    items: dict[str, tuple[int, int]] = {}
    for name in ('old', 'new', 'merged', 'combined'):
        photo = seed.photo(conn, project, name)
        item_key = seed.item(conn, project, photo, name)
        seed.detection(conn, project, photo, item_key, det)
        items[name] = (photo, item_key)
    _claim(conn, project, items['old'][0], 'old', 'Car', AUTOMOBILE)
    _claim(conn, project, items['new'][0], 'new', 'car', NEW_CAR)
    _claim(conn, project, items['merged'][0], 'merged', 'van', TRUCK)
    _opinion(conn, project, items['combined'][1], det, 'wagon', LORRY, 'combined')
    return World(project, items)


@pytest.fixture
def world(pg, pg_env) -> World:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM deployment_settings WHERE key = %s', (repair.KEY,))
        return _build(conn)


def _rows(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


def _former(pg: Any, project: uuid.UUID) -> list[tuple[Any, ...]]:
    return _rows(
        pg,
        'SELECT class_id, name_key, name, source FROM project_class_former_names '
        'WHERE project_id = %s ORDER BY class_id, name_key',
        project,
    )


def _rebuilds(pg: Any, project: uuid.UUID) -> list[tuple[Any, ...]]:
    return _rows(
        pg,
        "SELECT status FROM jobs WHERE project_id = %s AND kind = 'fold_rebuild'",
        project,
    )


def _scan(**options: Any) -> tuple[Any, bool]:
    with owner_connection(DatabaseSettings.from_env()) as conn:

        @contextlib.contextmanager
        def transaction() -> Any:
            with conn.begin():
                yield conn

        return rename_repair.scan(transaction, **options)


@pytest.fixture
def no_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A start sends its message to a broker this tier does not run."""
    monkeypatch.setattr(jobs_service.dispatching, 'dispatch', lambda _kind, _job_id: None)


class _Job:
    """What the body of ``fold_rebuild`` reads of its job, over the project's real sessions."""

    def __init__(self, project: uuid.UUID) -> None:
        self.project_id, self.resume_from = project, None

    def session(self) -> Any:
        return _session(self.project_id)

    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return False

    def slice_due(self) -> bool:
        return False

    async def checkpoint(self, _cursor: Any) -> None:
        return None

    async def progress(self, *_counts: Any) -> None:
        return None


def test_a_proven_rename_is_recorded_and_nothing_else(pg, world: World) -> None:
    _, done = _scan()
    assert done
    assert _former(pg, world.project) == [(AUTOMOBILE, 'car', 'Car', 'repair')]


def test_a_run_stopped_midway_resumes_and_a_second_run_changes_nothing(pg, world: World) -> None:
    times = iter([0.0, 0.0, 100.0])
    _, done = _scan(batch=1, budget_s=10.0, clock=lambda: next(times))
    assert not done
    _, done = _scan()
    assert done
    _, done = _scan(settle_s=0.0)  # the second pass
    assert done
    before = _former(pg, world.project)
    mark = _rows(pg, 'SELECT value FROM deployment_settings WHERE key = %s', repair.KEY)
    report, done = _scan()
    assert (done, report.batches) == (True, 0)
    assert _former(pg, world.project) == before
    assert _rows(pg, 'SELECT value FROM deployment_settings WHERE key = %s', repair.KEY) == mark


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'no_broker')
async def test_the_tick_queues_one_rebuild_of_a_repaired_project(pg, world: World) -> None:
    await asyncio.to_thread(rename_repair.repair_renamed_classes)
    assert _rebuilds(pg, world.project) == []
    await tick.tick()
    assert _rebuilds(pg, world.project) == [('queued',)]
    await tick.tick()  # a rebuild of the project is live
    assert _rebuilds(pg, world.project) == [('queued',)]


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'no_broker')
async def test_the_tick_reads_again_an_hour_after_the_first_reading(pg, world: World) -> None:
    await asyncio.to_thread(rename_repair.repair_renamed_classes)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        photo, _ = world.items['merged']
        # a label under a name 'truck' had: an old process renamed it after the first reading
        _claim(conn, world.project, photo, 'merged2', 'pickup', TRUCK)
    await tick.tick()
    assert (TRUCK, 'pickup', 'pickup', 'repair') not in _former(pg, world.project)
    _rows(
        pg,
        "UPDATE deployment_settings SET updated_at = now() - interval '2 hours' "
        'WHERE key = %s RETURNING key',
        repair.KEY,
    )
    await tick.tick()  # on the application role, over every project
    assert (TRUCK, 'pickup', 'pickup', 'repair') in _former(pg, world.project)
    [(mark,)] = _rows(pg, 'SELECT value FROM deployment_settings WHERE key = %s', repair.KEY)
    assert mark['passes_done'] == rename_repair.PASSES


@pytest.mark.parametrize(
    ('job', 'status', 'paused', 'due'),
    [
        (None, 'active', False, True),
        (('failed', 1), 'active', False, False),
        (('failed', 25), 'active', False, True),
        (('cancelled', 1), 'active', False, False),
        (('completed', 1), 'active', False, True),  # a worker of the previous version ran it
        (('queued', None), 'active', False, False),
        (None, 'archived', False, False),
        (None, 'active', True, False),
    ],
    ids=[
        'waiting',
        'failed-an-hour-ago',
        'failed-a-day-ago',
        'cancelled',
        'run-by-an-old-worker',
        'live',
        'archived',
        'paused',
    ],
)
def test_a_rebuild_is_due_only_where_one_may_start_now(
    pg, world: World, job: tuple[str, int | None] | None, status: str, paused: bool, due: bool
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE projects SET status = %s, paused_at = CASE WHEN %s THEN now() END '
            'WHERE id = %s',
            (status, paused, world.project),
        )
        if job is not None:
            conn.execute(
                'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, '
                "finished_at) VALUES (%s, 'fold_rebuild', 'jobs', %s, interval '1 day', 'test', "
                'now() - make_interval(hours => %s))',
                (world.project, *job),
            )
    assert (world.project in tick.read_and_list()) is due


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'no_broker')
async def test_the_rebuild_job_moves_the_labels_and_ends_the_ticks_work(pg, world: World) -> None:
    async def classes() -> dict[int, int | None]:
        rows = _rows(
            pg, 'SELECT item_key, class_id FROM item_state WHERE project_id = %s', world.project
        )
        return dict(rows)

    old, new = world.items['old'][1], world.items['new'][1]
    await rebuild.run(fake_job_context(_Job(world.project)))
    before = await classes()
    await asyncio.to_thread(_scan)
    async with _session(world.project) as s:
        assert await class_former_names.unrebuilt_repairs(s, world.project) == [(AUTOMOBILE, 'car')]
    await rebuild.run(fake_job_context(_Job(world.project)))
    after = await classes()
    assert (before[old], after[old]) == (NEW_CAR, AUTOMOBILE)
    assert (before[new], after[new]) == (NEW_CAR, NEW_CAR)
    async with _session(world.project) as s:
        assert await class_former_names.unrebuilt_repairs(s, world.project) == []
    await tick.tick()
    assert _rebuilds(pg, world.project) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_waiting_names_are_read_and_marked_by_index(pg, world: World) -> None:
    await asyncio.to_thread(_scan)
    project = world.project
    reads = await captured(lambda s: class_former_names.unrebuilt_repairs(s, project), project)
    writes = await captured(
        lambda s: class_former_names.mark_rebuilt(s, project, [(AUTOMOBILE, 'car')]), project
    )
    either = f'pk_project_class_former_names|{TO_REBUILD}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for statements in (reads, writes):
            check(conn, statements, project, indexes=(either,), count=1, small=True)


def _many_classes(conn: Any, projects: int = 200, classes: int = 100) -> uuid.UUID:
    """A registry table of the size a deployment holds; one project of it."""
    made = [make_project(conn, f'c{uuid.uuid4().hex[:10]}') for _ in range(projects)]
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) SELECT unnest(%s::uuid[]), %s',
        (made, classes),
    )
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key) '
        "SELECT p, c, 'c' || c, 'c' || c FROM unnest(%s::uuid[]) p, generate_series(0, %s) c",
        (made, classes - 1),
    )
    conn.execute('VACUUM ANALYZE project_classes')
    return made[0]


@pytest.mark.parametrize('runs', ['db-migrate', 'beat'])
def test_the_batch_reads_use_their_indexes(pg, world: World, runs: str) -> None:
    """As the owner (``db-migrate``) and as the application role over every project (the tick)."""
    role = {'role': pg.url('owner').username} if runs == 'db-migrate' else {}
    ranges = {'after': 0, 'through': 1}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        options: dict[str, Any] = {**role, 'settings': {'enable_seqscan': 'off'}}
        claims = explain_sql(conn, repair.CLAIM_PAIRS_SQL, ranges, **options)
        assert 'pk_claims' in claims
        opinions = explain_sql(
            conn, repair.OPINION_PAIRS_SQL, {**ranges, 'refused_via': 'combined'}, **options
        )
        assert 'pk_class_opinions' in opinions
        one = _many_classes(conn)
        classes = explain_sql(conn, repair.CLASSES_SQL, {'projects': [one]}, **role)
        # either index that leads with the project serves it
        assert 'pk_project_classes' in classes or 'ix_project_classes_name_key' in classes, classes
        assert 'Seq Scan' not in classes, classes
        explain_sql(
            conn,
            repair.RECORD_SQL,
            {'projects': [world.project], 'class_ids': [1], 'keys': ['a'], 'names': ['a']},
            **options,
        )
        bump = explain_sql(conn, repair.BUMP_SQL, {'projects': [world.project]}, **options)
        assert 'pk_class_registries' in bump
        limits = {'lock': '5s', 'statement': '60s'}
        explain_sql(conn, repair.LIMIT_WAITS_SQL, limits, **options)


def test_an_idle_ticks_reads_use_their_indexes_as_the_application_role(pg, world: World) -> None:
    """Once the rows were read twice, a tick reads the mark and asks which rebuild is due."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        _many_classes(conn)  # 200 projects, each with rebuilds that ended
        conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, '
            "finished_at) SELECT id, 'fold_rebuild', 'jobs', 'completed', interval '1 day', "
            "'test', now() - make_interval(hours => n) FROM projects, generate_series(1, 50) n"
        )
        conn.execute('VACUUM ANALYZE jobs')
        conn.execute('ANALYZE projects')
        options: dict[str, Any] = {'settings': {'enable_seqscan': 'off'}}
        for statement in (repair.READ_MARK_SQL, repair.MARK_AGE_SQL):
            plan = explain_sql(conn, statement, {'key': repair.KEY}, **options)
            assert 'pk_deployment_settings' in plan, plan
        params = {
            'kind': 'fold_rebuild',
            'live': sorted(job_states.ACTIVE),
            'ended': [job_states.CANCELLED, job_states.FAILED],
            'wait_s': 86_400.0,
        }
        due = explain_sql(conn, repair.DUE_SQL, params, **options)
        assert TO_REBUILD in due, due
        assert 'ix_jobs_project_recent' in due, due
        assert 'Seq Scan' not in due, due


def test_the_mark_and_the_ends_of_the_ranges_read_and_write_by_key(pg, world: World) -> None:
    with owner_connection(DatabaseSettings.from_env()) as conn, conn.begin():
        assert (repair.read_mark(conn), repair.mark_age_s(conn)) == (None, 0.0)
        repair.limit_waits(conn)
        repair.bump_registries(conn, [world.project])
        repair.write_mark(conn, {'claims_after': 1}, by='system')
        repair.write_mark(conn, {'claims_after': 2}, by='system')
        assert repair.read_mark(conn) == {'claims_after': 2}
        assert 0.0 <= repair.mark_age_s(conn) < 60.0
        assert repair.last_claim_id(conn) > 0
        assert repair.last_opinion_item(conn) >= world.items['combined'][1]
        found = repair.claim_pairs(conn, 0, repair.last_claim_id(conn))
        assert {(p.name, p.class_id) for p in found if p.project_id == world.project} == {
            ('Car', AUTOMOBILE),
            ('car', NEW_CAR),
            ('van', TRUCK),
        }
        ends = repair.last_opinion_item(conn)
        assert repair.opinion_pairs(conn, 0, ends, refused_via='combined') == []
        assert len(repair.classes_of(conn, [world.project])) == len(CLASSES)
        rows = [repair.FormerNameRow(world.project, TRUCK, 'rig', 'rig')]
        assert repair.record_former_names(conn, rows) == [world.project]
        assert repair.record_former_names(conn, rows) == []
        due = repair.projects_due_rebuild(conn, kind='fold_rebuild', wait_s=86_400.0)
        assert world.project in due


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_unresolved_count_reads_by_the_class_index(pg, world: World) -> None:
    """A project among others, most of its items with a class: the count reads the ones without."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        big = make_project(conn, f'u{uuid.uuid4().hex[:8]}')
        library(conn, big, 20_000)
        other = neighbour(conn, 100_000)
        conn.execute(
            'UPDATE item_state SET class_id = 1 + item_key %% 3 WHERE project_id = ANY(%s)',
            ([big, other],),
        )
        conn.execute(
            'UPDATE item_state SET class_id = NULL, class_unresolved = item_key %% 50 = 0 '
            'WHERE project_id = %s AND item_key %% 10 = 0',
            (big,),
        )
        conn.execute('VACUUM ANALYZE item_state')
        st = await captured(lambda s: state.count_unresolved(s, big), big)
        check(conn, st, big, indexes=('ix_item_state_class_updated',), count=1)
