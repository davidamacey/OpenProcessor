"""``GET /clusters/stats`` is read from the kept cluster summaries and equals a recount of the run
(pending the wave run: needs PostgreSQL 18).

``core_cluster_reads.category_counts`` sums ``sum_cluster_class_now`` (base rows written by the run's
fill plus the deltas ``store_states`` emits) instead of grouping the run's members. The recount here is
the old statement's join, with the live definition every cluster card uses (not excluded, not held out).
"""

from __future__ import annotations

import dataclasses
import uuid

import _cluster_world as cw
import psycopg
import pytest
from _research_seed import make_project

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import core_cluster_reads as reads, state, sum_compact
from src.db.session import async_session_factory, project_tx
from src.domain.fold_state import ItemFold
from src.domain.library_visibility import ActiveRule
from src.domain.results import ItemRow
from src.services.clustering import fill
from src.services.library.exclusion_filters import view_filter_of
from tests.domain.fold_support import folded, inputs, t


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

CLASSES = [1, 2]
RECOUNT = (
    'SELECT pc.display_no, count(*) FROM cluster_memberships m '
    'JOIN item_state s ON s.item_key = m.subject_key '
    'JOIN partition_clusters pc ON pc.partition_id = m.partition_id AND pc.cluster_uid = m.cluster_uid '
    'WHERE m.partition_id = %s AND s.class_id = ANY(%s) AND NOT s.excluded AND NOT s.holdout '
    'GROUP BY pc.display_no'
)
RECOUNT_ITEMS = (
    'SELECT count(*) FROM item_state WHERE project_id = %s AND class_id = ANY(%s) '
    'AND NOT excluded AND NOT holdout'
)


@pytest.fixture
def world(pg_env):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'rs-{uuid.uuid4().hex[:8]}')
        return pg_env, cw.seed_cluster_world(conn, project)


def _recount(pg, project: uuid.UUID, partition: uuid.UUID) -> tuple[dict[int, int], int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        by_cluster = {
            int(no): int(n) for no, n in conn.execute(RECOUNT, (partition, CLASSES)).fetchall()
        }
        items = conn.execute(RECOUNT_ITEMS, (project, CLASSES)).fetchone()
    assert items is not None
    return by_cluster, int(items[0])


async def _read(project: uuid.UUID, partition: uuid.UUID) -> tuple[dict[int, int], int]:
    async with async_session_factory()() as session, project_tx(session, project):
        counts = await reads.category_counts(session, partition, CLASSES, 1000)
        items = await reads.category_items(session, project, CLASSES)
    return counts, items


async def _fill(w: cw.ClusterWorld) -> None:
    assert await fill.fill_and_serve(
        async_session_factory(), w.project, w.pending, timeout_s=30
    ) == (fill.SERVING)
    await sum_compact.rebuild_tallies(async_session_factory(), w.project)
    await sum_compact.compact_all(async_session_factory(), w.project)


@pytest.mark.asyncio
async def test_the_sizes_after_a_run_equal_the_recount_and_the_unplaced_base(world) -> None:
    pg, w = world
    await _fill(w)
    counts, items = await _read(w.project, w.pending)
    recount, recount_items = _recount(pg, w.project, w.pending)
    assert counts == recount
    assert counts == {
        1: 1,
        2: 1,
    }  # the excluded and the held-out items of the world are not counted
    assert items == recount_items == 2


@pytest.mark.asyncio
async def test_the_sizes_in_view_leave_out_the_items_on_photos_a_rule_hides(world) -> None:
    """A rule hiding the photo of item 0 (cluster 1's only live item of the classes) and of the
    held-out item 3: cluster 1 is gone even under a cap of one cluster, cluster 2 keeps item 4, and
    the category counts one live item."""
    pg, w = world
    await _fill(w)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
            'SELECT DISTINCT photo_key, project_id, 1, now() FROM item_state WHERE project_id = %s '
            'ON CONFLICT DO NOTHING',
            (w.project,),
        )
        conn.execute(
            "UPDATE photo_state SET taken_local = '2019-06-01 12:00' WHERE photo_key = "
            '(SELECT photo_key FROM item_state WHERE item_key = %s)',
            (w.items[0],),
        )
    rule = ActiveRule(None, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-01'})
    view = view_filter_of(
        LibraryScope(project_id=w.project, location_policy='store', exclusion_rules=(rule,))
    )
    async with async_session_factory()() as session, project_tx(session, w.project):
        capped = await reads.category_counts(
            session, w.pending, CLASSES, 1, view.left_out, view.params
        )
        counts = await reads.category_counts(
            session, w.pending, CLASSES, 1000, view.left_out, view.params
        )
        items = await reads.category_items(session, w.project, CLASSES, view.left_out, view.params)
    assert (capped, counts, items) == ({2: 1}, {2: 1}, 1)


def _fold(pg, w: cw.ClusterWorld, index: int, **fields: object) -> tuple[int, ItemFold]:
    """The item of the world as ``store_states`` writes it, with ``fields`` changed."""
    _, class_id, validated, excluded, holdout, detector, confidence = cw.ITEMS[index]
    key = w.items[index]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT photo_key, crop_id FROM item_state WHERE item_key = %s', (key,)
        ).fetchone()
    assert row is not None
    photo, crop = row
    base = folded(inputs(item=ItemRow(crop_id=crop.hex, photo_key=photo, created_at=t(0))))
    state_fields = {
        'class_id': class_id,
        'class_validated': validated,
        'excluded': excluded,
        'holdout': holdout,
        'detector_class_name': detector or None,
        'detector_confidence': confidence,
        'detector_analyser_id': None,
        **fields,
    }
    return key, ItemFold(
        state=dataclasses.replace(base.state, **state_fields), boxes=(), conflicts=()
    )


@pytest.mark.asyncio
async def test_the_sizes_follow_the_writer_and_equal_the_recount_before_and_after_compaction(
    world,
) -> None:
    pg, w = world
    await _fill(w)
    folds = dict(
        [
            _fold(pg, w, 2, excluded=False),  # an excluded car of cluster 1 comes back
            _fold(pg, w, 3, holdout=False),  # a held-out truck of cluster 2 joins the training set
            _fold(pg, w, 4, class_id=1),  # a truck becomes a car
            _fold(pg, w, 0, excluded=True),  # a live car leaves
        ]
    )
    async with async_session_factory()() as session, project_tx(session, w.project):
        await state.store_states(session, w.project, folds=folds, box_keys={})
    recount, recount_items = _recount(pg, w.project, w.pending)
    assert recount == {1: 1, 2: 2}  # the writer moved the world, or the test checks nothing
    assert await _read(w.project, w.pending) == (recount, recount_items)  # deltas still pending
    await sum_compact.compact_all(async_session_factory(), w.project)
    assert await _read(w.project, w.pending) == (recount, recount_items)


@pytest.mark.asyncio
async def test_a_second_run_is_counted_alone_and_a_deleted_run_leaves_no_count(world) -> None:
    pg, w = world
    await _fill(w)
    assert (await _read(w.project, w.serving))[0] == {}  # a run never filled has no sizes
    await sum_compact.fill_partition(async_session_factory(), w.project, w.serving)
    await sum_compact.compact_all(async_session_factory(), w.project)
    older, _ = await _read(w.project, w.serving)
    assert older == _recount(pg, w.project, w.serving)[0]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM cluster_activations WHERE project_id = %s', (w.project,))
        conn.execute('ALTER TABLE cluster_partitions DISABLE TRIGGER USER')
        conn.execute('DELETE FROM cluster_partitions WHERE id = %s', (w.pending,))
        conn.execute('ALTER TABLE cluster_partitions ENABLE TRIGGER USER')
        left = conn.execute(
            'SELECT (SELECT count(*) FROM sum_cluster_class WHERE partition_id = %(p)s) + '
            '(SELECT count(*) FROM sum_deltas WHERE partition_id = %(p)s)',
            {'p': w.pending},
        ).fetchone()
    assert left == (0,)
    assert (await _read(w.project, w.pending))[0] == {}
    assert (await _read(w.project, w.serving))[0] == older
