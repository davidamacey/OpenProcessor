"""``cluster_run`` end to end on PostgreSQL, for both targets (lane FX-CR; pending the wave run: needs
PostgreSQL 18).

A project with a primary item space and a primary box space holds a few hundred items and boxes with
real-width vectors in three well-separated groups. The job handlers run through the shared fake job
context over the real database: the run reads the pool, fits, writes a partition whose memberships are
keyed by the seeded item or box keys (never wire ids), and the partition is activated and filled. The
test then reads what the screens read: the activation under the primary space's field, the card read,
the item filter's ``cluster_uids`` and the region cards. A second project's items and boxes, seeded
the same way, never enter the pool.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import psycopg
import pytest
from _item_read_support import seed_items
from _research_seed import make_job
from _vector_world import _seed_boxes, _space, new_project
from curation.jobs_a.ctx import FakeCtx
from sqlalchemy import text

from src.config.cluster_profile import TARGET_AXES, default_profile_body
from src.config.project_context import bind_project
from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos import (
    cluster_card_reads,
    config as config_repo,
    config_activations,
    region_cluster_reads,
)
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import to_wire
from src.services.clustering import activation as activation_service, fill
from src.services.clustering.job import cluster_fill, cluster_run
from src.services.curation.clustering.pool_snapshot import GOOD_BOX_STATES
from src.services.embedding_spaces.resolve import clear_cache
from src.services.projects import script_binding
from src.services.projects.registry import ProjectRegistry
from src.services.projects.script_binding import resolve_project


if TYPE_CHECKING:
    from collections.abc import Mapping

    from fixtures.postgres import PgDatabase

    from src.db.repos.embedding_spaces import SpaceRow
    from src.tasks.runtime.context import JobContext

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

GROUPS = 3
ITEMS = 300
OTHER_ITEMS = 60
SETTLED = 6  # items the pool leaves out (validated or set aside), and boxes that were rejected
NOISE = 0.1  # the norm of a member's offset from its group's direction (the directions are unit)
LEVEL = 'class'


@dataclass
class World:
    project: uuid.UUID
    slug: str
    other: uuid.UUID
    item_space: SpaceRow
    box_space: SpaceRow
    item_group: dict[int, int]  # every item key of the project -> its group
    box_group: dict[int, int]  # every box key of the project -> its group
    item_pool: set[int]
    box_pool: set[int]
    other_items: set[int]
    other_boxes: set[int]


def _unit_rows(rng: np.random.Generator, rows: int, dim: int) -> np.ndarray:
    raw = rng.standard_normal((rows, dim))
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def _store(
    conn: psycopg.Connection[Any],
    space: SpaceRow,
    project: uuid.UUID,
    group_of: Mapping[int, int],
    centres: np.ndarray,
    rng: np.random.Generator,
) -> None:
    dim = int(space.dim)
    noise = rng.standard_normal((len(group_of), dim)) * (NOISE / np.sqrt(dim))
    rows = []
    for (key, group), offset in zip(sorted(group_of.items()), noise, strict=True):
        vector = centres[group] + offset
        rows.append((key, project, '[' + ','.join(f'{v:.6f}' for v in vector) + ']'))
    conn.cursor().executemany(
        f'INSERT INTO {space.vector_table} (subject_key, project_id, input_rev, embedding) '
        f'VALUES (%s, %s, 0, CAST(%s AS halfvec({dim})))',
        rows,
    )


def _make_project(
    conn: psycopg.Connection[Any], items: int
) -> tuple[uuid.UUID, str, SpaceRow, SpaceRow]:
    project = new_project()
    slug = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchone()
    assert slug is not None
    conn.execute("UPDATE projects SET status = 'active' WHERE id = %s", (project,))
    seed_items(conn, project, items)
    conn.execute('UPDATE item_state SET class_validated = false WHERE project_id = %s', (project,))
    _seed_boxes(conn, project)
    return project, str(slug[0]), _space(project, Target.ITEM), _space(project, Target.BOX)


def _groups(
    conn: psycopg.Connection[Any], project: uuid.UUID, groups: int
) -> tuple[dict[int, int], dict[int, int]]:
    """Item key -> group and box key -> group (a box is in its item's group)."""
    item_keys = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key', (project,)
        )
    ]
    item_group = {key: n % groups for n, key in enumerate(item_keys)}
    boxes = conn.execute(
        'SELECT box_key, item_key FROM box_state WHERE project_id = %s ORDER BY box_key', (project,)
    ).fetchall()
    return item_group, {box: item_group[item] for box, item in boxes}


@pytest.fixture(autouse=True)
def _real_project_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The job resolves its project through the registry; the suite-wide stub knows ``default`` only."""

    async def load() -> ProjectRegistry:
        registry = ProjectRegistry()
        await registry.refresh_strict()
        return registry

    monkeypatch.setattr(script_binding, 'load_registry', load)


@pytest.fixture
def world(pg: PgDatabase, pg_registry: PgDatabase) -> World:
    """Built after ``pg_registry``, which empties the project tables at the start of each test."""
    clear_cache()
    rng = np.random.default_rng(7)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, slug, item_space, box_space = _make_project(conn, ITEMS)
        other, _, other_item_space, other_box_space = _make_project(conn, OTHER_ITEMS)
        item_group, box_group = _groups(conn, project, GROUPS)
        other_item_group, other_box_group = _groups(conn, other, GROUPS)
        dim = int(item_space.dim)
        for space, other_space, groups, other_groups in (
            (item_space, other_item_space, item_group, other_item_group),
            (box_space, other_box_space, box_group, other_box_group),
        ):
            centres = _unit_rows(rng, GROUPS, dim)
            _store(conn, space, project, groups, centres, rng)
            _store(conn, other_space, other, other_groups, _unit_rows(rng, GROUPS, dim), rng)
        item_keys, box_keys = sorted(item_group), sorted(box_group)
        validated, excluded = item_keys[:3], item_keys[3:SETTLED]
        conn.execute(
            'UPDATE item_state SET class_validated = true WHERE item_key = ANY(%s)', (validated,)
        )
        conn.execute('UPDATE item_state SET excluded = true WHERE item_key = ANY(%s)', (excluded,))
        rejected = box_keys[-SETTLED:]
        conn.execute("UPDATE box_state SET state = 'rejected' WHERE box_key = ANY(%s)", (rejected,))
        return World(
            project,
            slug,
            other,
            item_space,
            box_space,
            item_group,
            box_group,
            set(item_keys) - set(validated) - set(excluded),
            set(box_keys) - set(rejected),
            set(other_item_group),
            set(other_box_group),
        )


def _profile_body(w: World, target: str, activation: str) -> dict[str, Any]:
    space = w.item_space if target == 'item' else w.box_space
    body = default_profile_body(target, space.vector_field)
    if target == 'item':
        # FAISS starts from random rows; one start can put two centroids in one group and split another, and
        # the order of the pool decides which rows start (restarts keep the best, as the other cluster tests ask)
        body['params'] = {'n_clusters': GROUPS, 'nredo': 5}
    else:
        body['params'] = {'target_bucket_size': ITEMS // GROUPS}
    return {**body, 'activation': activation}


async def _activate_profile(w: World, target: str, activation: str) -> uuid.UUID:
    async with async_session_factory()() as session, project_tx(session, w.project):
        doc = await config_repo.save_config(
            session,
            project_id=w.project,
            kind='cluster_profile',
            name=f'{target}-{activation}',
            body=_profile_body(w, target, activation),
            expected_revision=None,
        )
        await config_activations.activate(
            session,
            project_id=w.project,
            axis=TARGET_AXES[target],
            config_id=doc.id,
            revision=doc.revision,
            expected_active=None,
        )
        return doc.id


def _ctx(w: World, conn: psycopg.Connection[Any], params: Mapping[str, Any]) -> JobContext:
    ctx = FakeCtx(w.project, make_job(conn, w.project, 'cluster_run'), params)
    ctx.project_slug = w.slug
    return cast('JobContext', ctx)


def _rows(pg: PgDatabase, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


async def _run_and_serve(
    pg: PgDatabase, w: World, target: str, activation: str
) -> tuple[dict[str, Any], uuid.UUID]:
    """The job as the queue runs it: the run, and for a human profile the person's activation and
    the fill job that follows it. Returns the run's result and the partition."""
    profile_id = await _activate_profile(w, target, activation)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        result = await cluster_run(_ctx(w, conn, {'target': target, 'level': LEVEL}))
        partition = uuid.UUID(result['partition_id'])
        assert result['status'] == 'success'
        pinned = conn.execute(
            'SELECT profile_config_id FROM cluster_partitions WHERE id = %s', (partition,)
        ).fetchone()
        assert pinned == (profile_id,)
        if activation == 'human':
            assert (result['activated'], result['serving']) == (False, False)
            assert not _rows(
                pg, 'SELECT 1 FROM cluster_activations WHERE project_id = %s', w.project
            )
            async with async_session_factory()() as session, project_tx(session, w.project):
                await activation_service.activate(
                    session,
                    project=w.project,
                    partition_id=partition,
                    expected_serving=None,
                    expected_revision=None,
                    by='test',
                )
            params = {'partition_id': str(partition), 'target': target, 'level': LEVEL}
            filled = await cluster_fill(_ctx(w, conn, params))
            assert filled == {'status': fill.SERVING, 'partition_id': str(partition)}
        else:
            assert (result['activated'], result['serving']) == (True, True)
    return result, partition


def _clusters(pg: PgDatabase, partition: uuid.UUID) -> dict[uuid.UUID | None, set[int]]:
    found: dict[uuid.UUID | None, set[int]] = {}
    for key, uid in _rows(
        pg, 'SELECT subject_key, cluster_uid FROM cluster_memberships WHERE partition_id = %s',
        partition,
    ):  # fmt: skip
        found.setdefault(uid, set()).add(key)
    return found


def _assert_partition(
    pg: PgDatabase,
    w: World,
    partition: uuid.UUID,
    result: Mapping[str, Any],
    *,
    target: str,
    group_of: Mapping[int, int],
    pool: set[int],
    foreign: set[int],
    space: SpaceRow,
) -> dict[uuid.UUID | None, set[int]]:
    """The partition is keyed by the seeded keys of the pool alone, its clusters are the groups, and
    the primary space's activation serves it."""
    row = _rows(
        pg,
        'SELECT project_id, target, level, embedding_field, status, n_items FROM cluster_partitions '
        'WHERE id = %s',
        partition,
    )
    assert row == [(w.project, target, LEVEL, space.vector_field, 'ready', len(pool))]
    assert result['n_items'] == len(pool)
    assert {r[0] for r in _rows(pg, 'SELECT DISTINCT project_id FROM cluster_memberships WHERE partition_id = %s', partition)} == {w.project}  # fmt: skip
    clusters = _clusters(pg, partition)
    assert set().union(*clusters.values()) == pool
    assert None not in clusters
    assert not set().union(*clusters.values()) & foreign
    assert not _rows(pg, 'SELECT 1 FROM partition_clusters WHERE partition_id = %s AND cluster_uid <> ALL(%s)', partition, list(clusters))  # fmt: skip
    for members in clusters.values():
        assert len({group_of[k] for k in members}) == 1, 'a cluster mixes two groups'
    assert {group_of[k] for k in pool} == set(range(GROUPS))
    assert result['n_clusters'] == len(clusters)
    served = _rows(
        pg,
        'SELECT serving_partition_id, pending_partition_id, embedding_field FROM cluster_activations '
        'WHERE project_id = %s AND target = %s AND level = %s',
        w.project,
        target,
        LEVEL,
    )
    assert served == [(partition, None, space.vector_field)]
    assert not _rows(pg, 'SELECT 1 FROM cluster_partitions WHERE project_id = %s', w.other)
    assert not _rows(pg, 'SELECT 1 FROM cluster_activations WHERE project_id = %s', w.other)
    return clusters


@pytest.mark.asyncio
@pytest.mark.parametrize('activation', ['auto_when_safe', 'human'])
async def test_an_item_run_writes_item_keys_and_serves_the_primary_space(
    pg: PgDatabase, world: World, activation: str
) -> None:
    result, partition = await _run_and_serve(pg, world, 'item', activation)
    clusters = _assert_partition(
        pg, world, partition, result, target='item', group_of=world.item_group,
        pool=world.item_pool, foreign=world.other_items, space=world.item_space,
    )  # fmt: skip
    assert len(clusters) == GROUPS
    assert sorted(len(m) for m in clusters.values()) == sorted(
        sum(1 for k in world.item_pool if world.item_group[k] == g) for g in range(GROUPS)
    )

    async with async_session_factory()() as session, project_tx(session, world.project):
        serving = await cluster_card_reads.serving(session, world.project)
        assert serving == cluster_card_reads.Serving(partition, filling=False)
        cards = await cluster_card_reads.card_rows(session, world.project, partition, cap=100)
        assert {c.cluster_uid: c.n for c in cards} == {u: len(m) for u, m in clusters.items()}
        assert await region_cluster_reads.serving_partitions(session, world.project) == []
        for uid, members in clusters.items():
            sql = item_filter_sql(
                ItemFilter(cluster_uids=[cast('uuid.UUID', uid)]),
                FilterScope(project_id=world.project),
            )
            found = await session.execute(
                text(
                    'SELECT s.item_key FROM item_state s WHERE s.project_id = :flt_project '
                    f'AND {sql.where}'
                ),
                {**sql.params, 'flt_project': world.project},
            )
            assert {r[0] for r in found} == members


@pytest.mark.asyncio
@pytest.mark.parametrize('activation', ['auto_when_safe', 'human'])
async def test_a_region_box_run_writes_box_keys_and_serves_the_primary_box_space(
    pg: PgDatabase, world: World, activation: str
) -> None:
    result, partition = await _run_and_serve(pg, world, 'region_box', activation)
    clusters = _assert_partition(
        pg, world, partition, result, target='region_box', group_of=world.box_group,
        pool=world.box_pool, foreign=world.other_boxes, space=world.box_space,
    )  # fmt: skip
    assert len(clusters) >= GROUPS

    async with async_session_factory()() as session, project_tx(session, world.project):
        assert await region_cluster_reads.serving_partitions(session, world.project) == [partition]
        assert await cluster_card_reads.serving(session, world.project) is None
        cards = await region_cluster_reads.region_cards(
            session,
            world.project,
            [partition],
            states=GOOD_BOX_STATES,
            max_rank=None,
            max_clusters=1000,
        )
    assert {c.cluster_uid: c.box_count for c in cards} == {u: len(m) for u, m in clusters.items()}


def _crop_ids(pg: PgDatabase, keys: set[int]) -> set[str]:
    """The wire ids of the items with these keys."""
    rows = _rows(pg, 'SELECT crop_id FROM items WHERE item_key = ANY(%s)', sorted(keys))
    return {to_wire(r[0]) for r in rows}


@pytest.mark.asyncio
async def test_a_diverse_selection_scoped_to_a_cluster_reads_that_clusters_vectors(
    pg: PgDatabase, world: World
) -> None:
    """``POST /select/diverse`` with a ``cluster_uid`` scope: the pool statements bind the filter's
    project (the serving-partition probe reads ``:flt_project``), so the count and the read answer
    with the cluster's own items."""
    from src.services.curation.selection.pool_fetch import fetch_pool, open_pool, pool_count
    from src.services.curation.selection.scope import pool_scope

    _result, partition = await _run_and_serve(pg, world, 'item', 'auto_when_safe')
    clusters = _clusters(pg, partition)
    uid = next(iter(clusters))
    async with async_session_factory()() as session, project_tx(session, world.project):
        query = await open_pool(
            session,
            world.project,
            pool_scope(item_filter=None, review_tab=None, cluster_uid=cast('uuid.UUID', uid)),
        )
        assert await pool_count(session, world.project, query, cap=1000) == len(clusters[uid])
        read = await fetch_pool(session, world.project, query, cap=1000)
    assert not read.truncated
    assert set(read.ids) == _crop_ids(pg, clusters[uid])


@pytest.mark.asyncio
@pytest.mark.parametrize('scope', ['residual', 'cluster'])
async def test_the_projection_job_writes_one_coordinate_row_per_pooled_item(
    pg: PgDatabase, world: World, scope: str
) -> None:
    """``POST /viz/projection/rebuild``'s job end to end: the pool is read from the record, UMAP fits
    it, and one ``item_projections`` row per pooled item is stored under the projection analyser."""
    from src.services.curation import embedding_viz

    members = world.item_pool
    cluster_uid = None
    if scope == 'cluster':
        _result, partition = await _run_and_serve(pg, world, 'item', 'auto_when_safe')
        cluster_uid, members = max(_clusters(pg, partition).items(), key=lambda kv: len(kv[1]))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        params = {
            'scope': scope,
            'cluster_uid': None if cluster_uid is None else str(cluster_uid),
            'max_n': embedding_viz.DEFAULT_MAX_N,
        }
        ctx = _ctx(world, conn, params)
        with bind_project(await resolve_project(world.slug)):
            result = await embedding_viz.run_projection_job(ctx)

    assert result == {
        'n_written': len(members),
        'projection_version': embedding_viz.VIZ_PROJECTION_VERSION,
    }
    stored = _rows(pg, 'SELECT item_key FROM item_projections WHERE project_id = %s', world.project)
    assert {r[0] for r in stored} == members
