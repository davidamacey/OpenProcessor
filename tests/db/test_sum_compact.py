"""The compactor, the rebuild and the writer wait on PostgreSQL 18 (pending the wave run).

Deltas are written as the superuser (the shape ``store_states`` inserts) and the repository functions
run as the application role inside ``project_tx``, so the row-level-security policies apply.
"""

from __future__ import annotations

import asyncio
import uuid

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project

from src.db.repos import sum_compact
from src.db.session import async_session_factory, project_tx
from src.domain import tallies


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture(scope='module')
def pg(pg_events):
    """``wait_for_writers`` waits for every transaction of the cluster, so the test of the wait needs
    a server of its own: on the shared server another xdist worker's open transaction keeps it
    waiting (``-m events_server -p no:xdist``, ``tests/fixtures/postgres_events.py``)."""
    return pg_events


ITEM_STATE_COLUMNS = (
    'item_key, project_id, photo_key, crop_id, bbox, area, rank, geometry_source, geometry_revision, '
    'region_revision, created_at, updated_at'
)


@pytest.fixture
def world(pg_env):
    """A project with two photos and rows in ``item_state``, as the superuser left them."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'sc-{uuid.uuid4().hex[:8]}')
        detector = seed.analyser(conn)
        photos = [seed.photo(conn, project, f'p{n}') for n in range(2)]
        items = [seed.item(conn, project, photos[n % 2], f'i{n}') for n in range(4)]
        for n, key in enumerate(items):
            seed.detection(conn, project, photos[n % 2], key, detector)
            conn.execute(
                f'INSERT INTO item_state ({ITEM_STATE_COLUMNS}, class_id, class_validated, holdout) '
                "VALUES (%s, %s, %s, %s, '{0.1,0.1,0.5,0.5}', 0.16, 1, 'detector', 0, 0, now(), now(), "
                '%s, %s, %s)',
                (
                    key,
                    project,
                    photos[n % 2],
                    seed.wire(project, f'i{n}'),
                    1 if n < 2 else None,
                    n == 0,
                    n == 3,
                ),
            )
        conn.execute(
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, lat, lon) '
            "VALUES (%s, %s, %s, 'ok', 1, 2)",
            (photos[0], project, detector),
        )
    return {'project': project, 'photos': photos, 'items': items, 'pg': pg_env}


def _super(world):
    return psycopg.connect(world['pg'].conninfo('super'), autocommit=True)


def _view(conn, view: str, project, order: str) -> list[tuple]:
    return conn.execute(
        f'SELECT * FROM {view} WHERE project_id = %s ORDER BY {order}', (project,)
    ).fetchall()


def _summed(conn, view: str, project, keys: str) -> dict[tuple, int]:
    rows = conn.execute(
        f'SELECT {keys}, sum(n) FROM {view} WHERE project_id = %s GROUP BY {keys} HAVING sum(n) <> 0',
        (project,),
    ).fetchall()
    return {tuple(r[:-1]): r[-1] for r in rows}


async def _rebuild_and_compact(world) -> dict[int, int]:
    corrected = await sum_compact.rebuild_tallies(async_session_factory(), world['project'])
    while True:
        async with async_session_factory()() as session, project_tx(session, world['project']):
            if not await sum_compact.compact_batch(session, world['project']):
                return corrected


@pytest.mark.asyncio
async def test_the_rebuild_counts_every_kind_from_the_state_tables_and_a_second_finds_nothing(
    world,
) -> None:
    first = await _rebuild_and_compact(world)
    assert first[tallies.KIND_ITEMS] > 0
    assert first[tallies.KIND_PHOTO_COUNTS] > 0
    second = await _rebuild_and_compact(world)
    assert not any(second.values()), second
    with _super(world) as conn:
        project = world['project']
        assert sum(_summed(conn, 'sum_items_now', project, 'class_id').values()) == 4
        located = _summed(conn, 'sum_photos_now', project, 'located')
        assert located == {(True,): 1, (False,): 1}
        counts = {r[0]: r[1:] for r in conn.execute(
            'SELECT photo_key, n, labeled, validated, unlabeled, in_holdout FROM photo_counts_now '
            'WHERE project_id = %s', (project,))}  # fmt: skip
        assert sum(c[0] for c in counts.values()) == 3  # the holdout item is not on a card


@pytest.mark.asyncio
async def test_a_pending_delta_of_an_erased_photo_is_not_drift(world) -> None:
    """The erasure cascades the photo's base row away; a delta written before it stays until the
    compactor drops it. No reader asks for that photo, so the rebuild must not correct it."""
    await _rebuild_and_compact(world)
    photo = world['photos'][1]
    with _super(world) as conn:
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, photo_key, n, m) VALUES (%s, %s, %s, -2, ARRAY[-1, 0, 0, 0])',
            (world['project'], tallies.KIND_PHOTO_COUNTS, photo),
        )
        conn.execute('DELETE FROM photos WHERE photo_key = %s', (photo,))
    corrected = await sum_compact.rebuild_tallies(async_session_factory(), world['project'])
    assert corrected[tallies.KIND_PHOTO_COUNTS] == 0, corrected


@pytest.mark.asyncio
async def test_a_batch_moves_at_most_the_batch_and_the_views_never_change(world) -> None:
    await _rebuild_and_compact(world)
    project = world['project']
    with _super(world) as conn:
        for n in range(5):
            conn.execute(
                'INSERT INTO sum_deltas (project_id, kind, source, class_id, class_source, label_source, '
                'class_validated, excluded, holdout, n) VALUES (%s, 1, %s, 9, %s, %s, false, false, false, 1)',
                (project, 'test', f'src{n % 2}', ''),
            )
        before = _summed(conn, 'sum_items_now', project, 'source, class_id, class_source')
    async with async_session_factory()() as session, project_tx(session, project):
        moved = await sum_compact.compact_batch(session, project, batch=2)
    assert moved == 2
    with _super(world) as conn:
        assert (
            conn.execute(
                'SELECT count(*) FROM sum_deltas WHERE project_id = %s', (project,)
            ).fetchone()[0]
            == 3
        )
        assert _summed(conn, 'sum_items_now', project, 'source, class_id, class_source') == before


@pytest.mark.asyncio
async def test_two_compactors_that_meet_apply_every_delta_once(world) -> None:
    project = world['project']
    with _super(world) as conn:
        for _ in range(40):
            conn.execute(
                'INSERT INTO sum_deltas (project_id, kind, source, class_id, class_source, label_source, '
                'class_validated, excluded, holdout, n) VALUES (%s, 1, %s, 5, %s, %s, false, false, false, 1)',
                (project, 'test', 'x', ''),
            )

    async def one() -> int:
        async with async_session_factory()() as session, project_tx(session, project):
            return await sum_compact.compact_batch(session, project, batch=25)

    async with asyncio.TaskGroup() as group:
        first, second = group.create_task(one()), group.create_task(one())
    assert first.result() + second.result() <= 40
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            if not await sum_compact.compact_batch(session, project):
                break
    with _super(world) as conn:
        total = conn.execute(
            "SELECT n FROM sum_items WHERE project_id = %s AND source = 'test' AND class_id = 5",
            (project,),
        ).fetchone()
    assert total == (40,)


@pytest.mark.asyncio
async def test_a_count_delta_for_an_erased_photo_is_dropped_not_applied(world) -> None:
    project = world['project']
    with _super(world) as conn:
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, photo_key, n, m) VALUES (%s, 6, 987654321, 1, %s)',
            (project, [0, 0, 1, 0]),
        )
    async with async_session_factory()() as session, project_tx(session, project):
        assert await sum_compact.compact_batch(session, project) == 1
    with _super(world) as conn:
        assert (
            conn.execute(
                'SELECT count(*) FROM photo_counts WHERE photo_key = 987654321'
            ).fetchone()[0]
            == 0
        )


async def _wait_until_a_compactor_waits_on_a_lock(conn) -> None:
    for _ in range(100):
        waiting = conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
            "AND query LIKE '%FROM sum_deltas%'"
        ).fetchone()[0]
        if waiting:
            return
        await asyncio.sleep(0.1)
    raise AssertionError('the compactor never waited on the erasing transaction')


@pytest.mark.asyncio
async def test_a_photo_erased_while_the_batch_runs_drops_its_delta_instead_of_failing(
    world,
) -> None:
    """The walk's teardown erased photos while the compactor ran: the erasure was in flight (it held
    the photo) when the batch read ``photos``, and committed before the insert's foreign key check.
    The batch must wait for it, drop the delta and not raise ``ForeignKeyViolation``."""
    project, photo = world['project'], world['photos'][1]
    with _super(world) as conn:
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, photo_key, n, m) VALUES (%s, 6, %s, 1, %s)',
            (project, photo, [0, 0, 1, 0]),
        )
    with (
        psycopg.connect(world['pg'].conninfo('super')) as eraser,
        _super(world) as watcher,
    ):
        eraser.execute('DELETE FROM photos WHERE photo_key = %s', (photo,))  # not committed yet

        async def compact() -> int:
            async with async_session_factory()() as session, project_tx(session, project):
                return await sum_compact.compact_batch(session, project)

        task = asyncio.create_task(compact())
        try:
            async with asyncio.timeout(30):
                await _wait_until_a_compactor_waits_on_a_lock(watcher)
                eraser.commit()
                moved = await task
        finally:
            if not task.done():
                task.cancel()
    assert moved == 1
    with _super(world) as conn:
        assert (
            conn.execute(
                'SELECT count(*) FROM photo_counts WHERE photo_key = %s', (photo,)
            ).fetchone()[0]
            == 0
        )


@pytest.mark.asyncio
async def test_pending_deltas_are_seen_by_has_pending_and_gone_after_compaction(world) -> None:
    project = world['project']
    async with async_session_factory()() as session, project_tx(session, project):
        assert not await sum_compact.has_pending(session, project)
    with _super(world) as conn:
        conn.execute('INSERT INTO sum_deltas (project_id, kind, detector, state, n) VALUES (%s, 4, %s, %s, 1)',
                     (project, 'yolo', 'accepted'))  # fmt: skip
    async with async_session_factory()() as session, project_tx(session, project):
        assert await sum_compact.has_pending(session, project)
        await sum_compact.compact_batch(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        assert not await sum_compact.has_pending(session, project)


@pytest.mark.asyncio
async def test_the_wait_returns_true_when_no_writer_is_in_flight_and_false_while_one_is(
    world,
) -> None:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        assert await sum_compact.wait_for_writers(session, timeout_s=5.0)
    holder = psycopg.connect(world['pg'].conninfo('super'))
    try:
        holder.execute('SELECT txid_current()')  # an open transaction with an id
        async with async_session_factory()() as session, project_tx(session, world['project']):
            assert not await sum_compact.wait_for_writers(session, timeout_s=0.5)
    finally:
        holder.rollback()
        holder.close()
    async with async_session_factory()() as session, project_tx(session, world['project']):
        assert await sum_compact.wait_for_writers(session, timeout_s=5.0)


@pytest.mark.asyncio
async def test_one_delta_of_each_cluster_kind_is_folded_and_none_is_dropped(world) -> None:
    """Kinds 7 to 10 reach their base tables and the card (15b 6.5); the compactor once deleted
    every kind but upserted only 1 to 6."""
    import _cluster_world as cw
    from _research_seed import make_profile

    project = world['project']
    with _super(world) as conn:
        w = cw.seed_cluster_world(conn, project)
        cluster = w.clusters[0]
        run = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, algorithm_version, '
            "profile_config_id, profile_revision, finished_at) VALUES (%s, 'item', 'full', 'current', "
            "'{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
            (project, *make_profile(conn, project, 'near_dup_profile')),
        ).fetchone()[0]
        group = uuid.uuid4()
        head = 'INSERT INTO sum_deltas (project_id, kind, partition_id, cluster_uid, detector_class_name'
        conn.execute(
            f'{head}, n, m, conf_sum, max_updated) VALUES (%s, 7, %s, %s, %s, 3, ARRAY[4, 2, 1, 2], 1.5, now())',
            (project, w.pending, cluster, 'car'),
        )
        conn.execute(
            f'{head}, class_id, n) VALUES (%s, 8, %s, %s, %s, 5, 2)',
            (project, w.pending, cluster, 'car'),
        )
        conn.execute(
            f'{head}, tab, n) VALUES (%s, 9, %s, %s, %s, %s, 2)',
            (project, w.pending, cluster, 'car', 'to_label'),
        )
        conn.execute(
            f'{head}, run_id, group_id, n) VALUES (%s, 10, %s, %s, %s, %s, %s, 2)',
            (project, w.pending, cluster, 'car', run, group),
        )
    async with async_session_factory()() as session, project_tx(session, project):
        assert await sum_compact.compact_batch(session, project) == 4
    with _super(world) as conn:
        assert conn.execute(
            'SELECT count(*) FROM sum_deltas WHERE project_id = %s', (project,)
        ).fetchone() == (0,)
        base = conn.execute(
            'SELECT n_all, n_live, labelled_live, validated_live, conf_n_live, conf_sum_live '
            'FROM sum_cluster WHERE partition_id = %s',
            (w.pending,),
        ).fetchall()
        assert base == [(4, 3, 2, 1, 2, 1.5)]
        assert conn.execute('SELECT class_id, n FROM sum_cluster_class').fetchall() == [(5, 2)]
        assert conn.execute('SELECT tab, n FROM sum_cluster_review').fetchall() == [('to_label', 2)]
        assert conn.execute('SELECT group_id, n FROM sum_cluster_dup').fetchall() == [(group, 2)]
        card = conn.execute(
            'SELECT n_live, top_class_ids, top_det, dup_groups, needs_review FROM sum_cluster_card '
            'WHERE partition_id = %s AND cluster_uid = %s',
            (w.pending, cluster),
        ).fetchall()
        assert card == [(3, [5], 'car', 1, 2)]  # fmt: skip
