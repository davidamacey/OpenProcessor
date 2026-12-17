"""Plans of the field probes (lane S9e-i; pending the wave run: needs PostgreSQL 18); the last test is
``has_probe_predictions`` (lane S9e-ii), which shares the probe-results read.

Each probe of :func:`src.db.repos.field_presence.fields_present` is an ``EXISTS`` that one index
row answers: ``ix_item_state_detector_confidence``, ``ix_item_state_review_confidence`` (or
``ix_item_state_class_confidence``, the same order, when it is the smaller),
``ix_cluster_memberships_score``, ``ix_item_projections_project_id``, the vector table's primary key,
``ix_item_scores_score``; ``ix_probe_predictions_entropy`` serves the probe results. None of them holds a
sequential scan of a large table, whether the project carries the field or not (a project beside others
that do). The world is ``_vector_world``'s project (100,000 items, vectors, a neighbour) given every field,
and a second 100,000-item project that carries none, all analysed; no planner option is set. With
``OP_CH2_SEED_PROJECT`` the gate's project is read as it is.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import seed_items
from _plan_seed import probe_rows, projection_rows, score_rows
from _research_seed import make_partition
from _site_plan import run
from _vector_world import (
    ROWS,
    SEARCH_WORLD_SEED,
    WORLD_TABLES,
    _space,
    new_project,
    recipe_env,
    world_from_handle,
)
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos.field_presence import fields_present
from src.db.repos.review_counts import has_item_scores, has_probe_predictions
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
LARGE = (
    'item_state',
    'cluster_memberships',
    'item_projections',
    'item_scores',
    'probe_predictions',
)


@dataclass
class Ctx:
    project: uuid.UUID
    partition: uuid.UUID | None
    vector_field: str | None
    vector_table: str | None
    carries: bool
    """Whether the project holds the fields (every probe answers ``True``), else none of them."""


def _score_the_world(conn: psycopg.Connection[Any], world: World) -> uuid.UUID:
    project = world.project
    conn.execute(
        'UPDATE item_state SET detector_confidence = random() WHERE project_id = %s '
        'AND item_key %% 100 <> 0',
        (project,),
    )
    score_rows(conn, project)
    # the other projects' rows come first in each result table, so the project is a minority of it; the
    # scatter holds only a sample of the project's items
    umap = 0
    for other in conn.execute(
        'SELECT DISTINCT project_id FROM item_state WHERE project_id <> %s', (project,)
    ).fetchall():
        umap = projection_rows(conn, other[0])
        probe_rows(conn, other[0])
    conn.execute(
        'INSERT INTO item_projections (item_key, project_id, analyser_id, x, y) SELECT item_key, '
        'project_id, %s, random(), random() FROM item_state WHERE project_id = %s '
        'AND item_key %% 100 = 0 ORDER BY item_key',
        (umap, project),
    )
    probe_rows(conn, project, every=3)  # the probe covers a third of the project
    partition = make_partition(conn, project)
    conn.execute('SET session_replication_role = replica')  # members of a partition built by a seed
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
        'score) SELECT %s, %s, item_key, md5((item_key %% 300)::text)::uuid, random() '
        'FROM item_state WHERE project_id = %s ORDER BY item_key',
        (partition, project, project),
    )
    conn.execute('SET session_replication_role = origin')
    return partition


def _seeded_context(conn: psycopg.Connection[Any], project: uuid.UUID) -> Ctx:
    space = conn.execute(
        "SELECT vector_field, vector_table FROM embedding_spaces WHERE project_id = %s AND target = 'item' "
        "AND role = 'primary'",
        (project,),
    ).fetchone()
    partition = conn.execute(
        "SELECT serving_partition_id FROM cluster_activations WHERE project_id = %s AND target = 'item' "
        "AND level = 'class' ORDER BY updated_at DESC LIMIT 1",
        (project,),
    ).fetchone()
    return Ctx(
        project,
        partition[0] if partition else None,
        space[0] if space else None,
        space[1] if space else None,
        carries=True,
    )


def _ctx_handle(ctx: Ctx) -> dict[str, Any]:
    return {**asdict(ctx), 'project': str(ctx.project), 'partition': str(ctx.partition)}


def _ctx_from_handle(fields: Mapping[str, Any]) -> Ctx:
    return Ctx(
        uuid.UUID(fields['project']),
        uuid.UUID(fields['partition']),
        fields['vector_field'],
        fields['vector_table'],
        carries=fields['carries'],
    )


def _extras(conn: psycopg.Connection[Any], handle: dict[str, Any]) -> dict[str, Any]:
    world = world_from_handle(handle)
    partition = _score_the_world(conn, world)
    with recipe_env(conn):
        bare = new_project()
        bare_space = _space(bare, Target.ITEM)
        partition_bare = make_partition(conn, bare)
    seed_items(conn, bare, ROWS)
    conn.execute('UPDATE item_state SET class_confidence = NULL WHERE project_id = %s', (bare,))
    for table in ('item_state', 'item_scores', 'probe_predictions', 'item_projections'):
        conn.execute(f'ANALYZE {table}')
    conn.execute('ANALYZE cluster_memberships')
    conn.execute(f'ANALYZE {world.item_space.vector_table}')
    return {
        **handle,
        'contexts': [
            _ctx_handle(
                Ctx(
                    world.project,
                    partition,
                    world.item_space.vector_field,
                    world.item_space.vector_table,
                    carries=True,
                )
            ),
            _ctx_handle(
                Ctx(
                    bare,
                    partition_bare,
                    bare_space.vector_field,
                    bare_space.vector_table,
                    carries=False,
                )
            ),
        ],
    }


PG_SEED = Seed(
    _extras,
    on=SEARCH_WORLD_SEED,
    defer_foreign_keys=(
        *WORLD_TABLES,
        'item_scores',
        'probe_predictions',
        'item_projections',
        'cluster_memberships',
    ),
)


@pytest.fixture(scope='module')
def planner(pg: PgDatabase) -> Any:
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, [_seeded_context(conn, row[0])]
            return
        handle = seed_handle(pg, PG_SEED)
        yield conn, [_ctx_from_handle(fields) for fields in handle['contexts']]


FIELDS = [
    'detector_confidence',
    'confidence',
    'cluster_score',
    'viz_x',
    'mistakenness_score',
    'uniqueness_score',
    'probe_pred_entropy',
]


def _fields_read(ctx: Ctx) -> Callable[[Any], Awaitable[dict[str, bool | None]]]:
    fields = [*FIELDS, *([ctx.vector_field] if ctx.vector_field else [])]
    return lambda session: fields_present(
        session,
        ctx.project,
        fields,
        partition_id=ctx.partition,
        vector_field=ctx.vector_field,
        vector_table=ctx.vector_table,
    )


def test_no_probe_reads_a_large_table_in_full_and_each_names_its_index(planner: Any) -> None:
    conn, contexts = planner
    for ctx in contexts:
        found, plans = run(conn, ctx.project, _fields_read(ctx), entities=True)
        if not SEED_PROJECT:
            assert set(found.values()) == {ctx.carries}, found
        statement = plans[0]
        table = (ctx.vector_table or '').split('.', 1)[-1]
        for table_name in (*LARGE, table):
            if table_name:
                for plan in plans:
                    assert f'Seq Scan on {table_name}' not in plan, plan
        # The confidence probe has two indexes of the same order, (project_id, class_confidence,
        # crop_id): the review one (partial on the review predicate) and the class one (partial on a
        # confidence). A validated class carries no confidence (the fold's class decision), so the
        # class index holds no validated item and its filter only skips the excluded or dismissed
        # ones; the planner reads whichever index is smaller. Our seed gives validated items a
        # confidence, which makes the review index the smaller; the gate's product-folded world
        # makes the class index the smaller. Either reads the first row of the probe's order.
        review = 'ix_item_state_review_confidence'
        if review not in statement:
            review = 'ix_item_state_class_confidence'
        for index, alone in (
            ('ix_item_state_detector_confidence', None),
            (review, None),
            ('ix_item_projections_project_id', None),
            ('ix_item_scores_score', 'ix_item_scores_project_id'),
            ('ix_probe_predictions_entropy', 'ix_probe_predictions_project_id'),
        ):
            # a project with no row at all in a result table is read through that table's project
            # index: the planner knows the range is empty, which is as cheap
            assert index in statement or (not ctx.carries and alone and alone in statement), (
                statement
            )
        if ctx.partition is not None:
            assert 'ix_cluster_memberships_score' in statement, statement
        if table:
            assert f'{table}_pkey' in statement, statement


@pytest.mark.not_at_scale
def test_a_project_without_the_fields_answers_false_from_the_same_probes(planner: Any) -> None:
    # the bare project is our seed's own; the gate's world holds only the seeded project
    conn, contexts = planner
    absent = contexts[1]
    found, _ = run(conn, absent.project, _fields_read(absent), entities=True)
    assert set(found.values()) == {False}, found


def test_has_probe_predictions_reads_one_index_row(planner: Any) -> None:
    """The review rail's and the next-steps card's probe question is the ordered read, not a plain
    ``EXISTS`` (which plans as a scan of ``probe_predictions`` while other projects' rows come first)."""
    conn, contexts = planner
    for ctx in contexts:
        found, plans = run(
            conn,
            ctx.project,
            lambda session, project=ctx.project: has_probe_predictions(session, project),
            entities=True,
        )
        if not SEED_PROJECT:
            assert found is ctx.carries
        plan = plans[0]
        assert 'Seq Scan on probe_predictions' not in plan, plan
        assert 'ix_probe_predictions_entropy' in plan or (
            not ctx.carries and 'ix_probe_predictions_project_id' in plan
        ), plan


def test_has_item_scores_reads_one_index_row(planner: Any) -> None:
    """The review rail's scores question is the ordered read of ``ix_item_scores_score`` (a project
    that carries none is read through the table's project index), not a plain ``EXISTS``."""
    conn, contexts = planner
    for ctx in contexts:
        found, plans = run(
            conn,
            ctx.project,
            lambda session, project=ctx.project: has_item_scores(session, project, 'mistakenness'),
            entities=True,
        )
        if not SEED_PROJECT:
            assert found is ctx.carries
        plan = plans[0]
        assert 'Seq Scan on item_scores' not in plan, plan
        assert 'ix_item_scores_score' in plan or (
            not ctx.carries and 'ix_item_scores_project_id' in plan
        ), plan
