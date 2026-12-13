"""The raw labels and new-class proposals on the record (pending the wave run: needs PostgreSQL 18).

Plans at library size: a project of 100,000 items, a tenth of them with a VLM opinion that carries a raw
label (fifty distinct ones, clustered) and one in a hundred a pending new-class proposal, another
project's rows beside (``_vector_world.search_world``, the planner left at its defaults). Pass rule:
``label_counts`` and ``raw_label_clusters`` name ``ix_class_opinions_raw_label`` and hold no sequential
scan of ``class_opinions``; the proposal reads name ``ix_class_opinions_proposed``. A small project pins
what each statement picks, and the clustering script's write and its second run.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import seed_items
from _vector_world import (
    WORLD_TABLES,
    World,
    _no_scan_of,
    _plan_run,
    search_world_seed,
    world_from_handle,
)
from fixtures.job_rows import make_project
from fixtures.seed_cache import Seed, seed_handle

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.queries.item_filter import FilterScope, item_filter_sql, visibility_clauses
from src.db.repos import raw_labels
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import to_wire
from src.services.curation import review_terms
from src.services.curation.raw_label_clusters import hash_embed, stable_label_cluster_id


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fixtures.postgres import PgDatabase


pytestmark = pytest.mark.db

QUEUE = ItemFilter(review_tab='new_class_proposals')


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    """Raw labels on a tenth of the items (one in twenty matched, the rest unmatched), a pending
    proposal on one in a hundred, and a cluster row for each of the fifty labels."""
    handle = search_world_seed(conn)
    project = uuid.UUID(handle['project'])
    analyser = seed.analyser(conn, 'vlm', 'plan-raw-labels')
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        "class_name, raw_label) SELECT item_key, project_id, 'vlm', %s, "
        "CASE WHEN item_key %% 20 = 0 THEN 'matched' ELSE 'unmatched' END, "
        "CASE WHEN item_key %% 20 = 0 THEN 'car' END, 'label ' || ((item_key / 10) %% 50) "
        'FROM item_state WHERE project_id = %s AND item_key %% 10 = 0',
        (analyser, project),
    )
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        "proposed_class) SELECT item_key, project_id, 'vlm', %s, 'new_class_pending', "
        "'proposal ' || (item_key %% 7) FROM item_state WHERE project_id = %s "
        'AND item_key %% 100 = 1',
        (analyser, project),
    )
    conn.execute(
        "UPDATE item_state SET class_source = 'vlm_new_class_pending', class_id = NULL "
        'WHERE project_id = %s AND item_key %% 100 = 1',
        (project,),
    )
    conn.execute(
        'INSERT INTO raw_label_clusters (project_id, raw_label, analyser_id, label_cluster_id, '
        "cluster_name, distance) SELECT %s, 'label ' || g, %s, g %% 10, 'cluster ' || (g %% 10), 0 "
        'FROM generate_series(0, 49) g',
        (project, analyser),
    )
    # every item has a classifier opinion without a raw label, as in a library: the labelled ones
    # are a tenth of the table, so the partial index is the way to them
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        "class_name) SELECT item_key, project_id, 'classifier', %s, 'model', 'car' "
        'FROM item_state WHERE project_id = %s',
        (seed.analyser(conn, 'classifier', 'plan-raw-labels-cls'), project),
    )
    conn.execute('ANALYZE class_opinions')
    conn.execute('ANALYZE raw_label_clusters')
    conn.execute('ANALYZE item_state')
    return handle


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        *WORLD_TABLES,
        'class_opinions',
        'raw_label_clusters',
    ),
)


@pytest.fixture(scope='module')
def labelled(pg: PgDatabase) -> World:
    return world_from_handle(seed_handle(pg, PG_SEED))


def _queue_where(world: World) -> Any:
    scope = FilterScope(
        item_vector_table=world.item_space.vector_table, item_space_id=world.item_space.id
    )
    return item_filter_sql(
        QUEUE, scope, extra=visibility_clauses(include_test=False, include_excluded=False)
    )


def test_label_counts_group_the_raw_label_index_without_scanning_the_opinions(
    pg: PgDatabase, labelled: World
) -> None:
    async def run(session: Any) -> Any:
        return (
            await raw_labels.label_counts(
                session, labelled.project, max_terms=100, unmatched_only=False
            ),
            await raw_labels.label_counts(
                session, labelled.project, max_terms=100, unmatched_only=True
            ),
        )

    (every, unmatched), plans = _plan_run(pg, run)
    assert len(every) == 50
    assert len(unmatched) == 25  # a label on an even tenth is matched
    assert sum(n for _, n in every) > 5_000
    _no_scan_of(plans, 'x.class_opinions')
    for plan in plans:
        assert 'ix_class_opinions_raw_label' in plan, plan


def test_the_clustered_labels_are_read_through_the_raw_label_index_and_joined_to_the_cluster_rows(
    pg: PgDatabase, labelled: World
) -> None:
    async def run(session: Any) -> Any:
        return await raw_labels.raw_label_clusters(session, labelled.project)

    rows, plans = _plan_run(pg, run)
    assert {r.raw_label for r in rows} == {f'label {n}' for n in range(50)}
    assert {r.label_cluster_id for r in rows} == set(range(10))
    _no_scan_of(plans, 'x.class_opinions')
    # the cluster table is one row per distinct label (bounded by the script's --max-terms), so it is
    # hashed; the large table is read through the index
    assert 'ix_class_opinions_raw_label' in plans[0], plans[0]


def test_the_proposal_reads_name_the_proposed_class_index(pg: PgDatabase, labelled: World) -> None:
    where = _queue_where(labelled)

    async def run(session: Any) -> Any:
        return (
            await raw_labels.proposal_groups(session, labelled.project, where, size=100, samples=3),
            await raw_labels.proposal_named_count(session, labelled.project, where),
        )

    (groups, named), plans = _plan_run(pg, run)
    assert len(groups) == 7
    assert sum(g.n for g in groups) == named > 500
    assert all(len(g.sample_crop_ids) == 3 for g in groups)
    _no_scan_of(plans, 'x.class_opinions')
    for plan in plans:
        assert 'ix_class_opinions_proposed' in plan, plan


# --- what the statements pick ------------------------------------------------------------------


@pytest.fixture
def small(pg: PgDatabase, bound_async_engine: object) -> Iterator[tuple[uuid.UUID, dict[str, int]]]:
    """A bound project of twelve items with raw labels; ``{label: item key}`` of the first of each."""
    slug = f'rl-{uuid.uuid4().hex[:6]}'
    project = make_project(pg, slug)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, project, 12)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        analyser = seed.analyser(conn, 'vlm', f'raw-{slug}')
        labels = (
            ['pickup truck'] * 4
            + ['pick-up truck'] * 3
            + ['forklift'] * 2
            + ['fork lift']
            + [None] * 2
        )
        outcomes = ['unmatched'] * 3 + ['matched'] + ['unmatched'] * 6 + ['empty'] * 2
        classes = [None, None, None, 'truck', *([None] * 8)]
        for key, label, outcome, cls in zip(keys, labels, outcomes, classes, strict=True):
            conn.execute(
                'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
                'class_name, raw_label) VALUES (%s, %s, %s, %s, %s, %s, %s)',
                (key, project, 'vlm', analyser, outcome, cls, label),
            )
    record = replace(new_project_record(slug, base_curation_config()), id=project)
    with bind_project(record):
        yield project, {f'{n}': k for n, k in enumerate(keys)}


@pytest.mark.asyncio
async def test_counts_come_most_used_first_and_unmatched_only_leaves_a_resolved_answer_out(
    small: tuple[uuid.UUID, dict[str, int]],
) -> None:
    project, _ = small
    async with async_session_factory()() as session, project_tx(session, project):
        every = await raw_labels.label_counts(session, project, max_terms=10, unmatched_only=False)
        unmatched = await raw_labels.label_counts(
            session, project, max_terms=10, unmatched_only=True
        )
        top = await raw_labels.label_counts(session, project, max_terms=1, unmatched_only=False)
    assert every == [('pickup truck', 4), ('pick-up truck', 3), ('forklift', 2), ('fork lift', 1)]
    assert unmatched == [
        ('pick-up truck', 3),
        ('pickup truck', 3),
        ('forklift', 2),
        ('fork lift', 1),
    ]
    assert top == [('pickup truck', 4)]


@pytest.mark.asyncio
async def test_the_script_writes_one_row_per_label_and_a_second_run_changes_nothing(
    small: tuple[uuid.UUID, dict[str, int]],
) -> None:
    from scripts.curation import cluster_raw_labels as script

    project, _ = small
    first = await script.run(embed=hash_embed, embedder='hash', distance_threshold=0.6, min_count=2)
    second = await script.run(
        embed=hash_embed, embedder='hash', distance_threshold=0.6, min_count=2
    )
    assert first['write'] == {'labels': 4, 'changed': 4}
    assert second['write'] == {'labels': 4, 'changed': 0}
    async with async_session_factory()() as session, project_tx(session, project):
        clusters = await raw_labels.raw_label_clusters(session, project)
    assert {c.raw_label for c in clusters} == {
        'pickup truck',
        'pick-up truck',
        'forklift',
        'fork lift',
    }
    for row in clusters:
        assert row.label_cluster_id == stable_label_cluster_id(row.cluster_name)
    # the review screen reads the same rows
    async with async_session_factory()() as session:
        body = await review_terms.raw_label_clusters(session, project, 50, 5)
    assert body['status'] == 'ok'
    pickup = next(c for c in body['clusters'] if c['cluster_name'] == 'pickup truck')
    assert pickup['n_crops'] == 7
    assert pickup['n_unmatched'] == 6
    assert pickup['parent_class_suggestion'] == 'truck'
    async with async_session_factory()() as session:
        terms = await review_terms.unmatched_terms(session, project, 10)
    assert [t['label'] for t in terms['top_terms']][:2] == ['pick-up truck', 'pickup truck']


@pytest.mark.asyncio
async def test_a_new_label_gets_a_row_and_the_others_keep_theirs(
    small: tuple[uuid.UUID, dict[str, int]], pg: PgDatabase
) -> None:
    from scripts.curation import cluster_raw_labels as script

    project, keys = small
    await script.run(embed=hash_embed, embedder='hash', distance_threshold=0.6, min_count=2)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE class_opinions SET raw_label = 'zebra crossing' WHERE item_key = %s",
            (keys['11'],),
        )
        conn.execute(
            'UPDATE class_opinions SET raw_label = NULL WHERE item_key = %s', (keys['10'],)
        )
    again = await script.run(embed=hash_embed, embedder='hash', distance_threshold=0.6, min_count=2)
    assert again['write']['changed'] == 1
    async with async_session_factory()() as session, project_tx(session, project):
        names = {c.raw_label for c in await raw_labels.raw_label_clusters(session, project)}
    assert 'zebra crossing' in names


def _pending(conn: Any, project: uuid.UUID, keys: list[int], labels: Sequence[str | None]) -> None:
    analyser = seed.analyser(conn, 'vlm', f'pend-{uuid.uuid4().hex[:6]}')
    for key, label in zip(keys, labels, strict=True):
        conn.execute(
            'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
            "proposed_class) VALUES (%s, %s, 'vlm', %s, 'new_class_pending', %s) "
            'ON CONFLICT (item_key, source) DO UPDATE SET outcome = EXCLUDED.outcome, '
            'proposed_class = EXCLUDED.proposed_class',
            (key, project, analyser, label),
        )
        conn.execute(
            "UPDATE item_state SET class_source = 'vlm_new_class_pending', class_id = NULL, "
            'class_validated = false, excluded = false, holdout = false WHERE item_key = %s',
            (key,),
        )


@pytest.mark.asyncio
async def test_the_summary_serves_each_proposed_name_with_its_count_and_at_most_three_samples(
    small: tuple[uuid.UUID, dict[str, int]], pg: PgDatabase
) -> None:
    project, keys = small
    ordered = [keys[str(n)] for n in range(12)]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        _pending(conn, project, ordered[:5], ['sidecar'] * 4 + ['trailer'])
        # an excluded item is out of the queue, so out of the summary
        _pending(conn, project, ordered[5:6], ['sidecar'])
        conn.execute('UPDATE item_state SET excluded = true WHERE item_key = %s', (ordered[5],))
        wire = {
            r[0]: to_wire(r[1])
            for r in conn.execute(
                'SELECT item_key, crop_id FROM item_state WHERE project_id = %s', (project,)
            )
        }
    async with async_session_factory()() as session, project_tx(session, project):
        scope = FilterScope()
        where = item_filter_sql(
            QUEUE, scope, extra=visibility_clauses(include_test=False, include_excluded=False)
        )
        groups = await raw_labels.proposal_groups(session, project, where, size=10, samples=3)
        named = await raw_labels.proposal_named_count(session, project, where)
    assert [(g.label, g.n) for g in groups] == [('sidecar', 4), ('trailer', 1)]
    assert len(groups[0].sample_crop_ids) == 3
    assert set(groups[0].sample_crop_ids) <= {wire[k] for k in ordered[:4]}
    assert groups[1].sample_crop_ids == [wire[ordered[4]]]
    assert named == 5
