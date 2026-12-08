"""Whether an item of the project carries a sort field (lane S9e-i): ``True``, ``False``, or ``None`` for a
field no index answers. Each probe is read as the app role inside ``project_tx``, so the project predicate
and row security both keep another project's rows out. Run by the wave (needs PostgreSQL).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project as new_project_row, seed_items
from _plan_seed import probe_rows, projection_rows, score_rows
from _research_seed import make_partition

from src.db.repos.field_presence import fields_present
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

NEIGHBOUR_ITEMS = 300


def _present(
    world: World,
    fields: list[str],
    *,
    project: uuid.UUID | None = None,
    partition: uuid.UUID | None = None,
    vectors: bool = True,
) -> dict[str, bool | None]:
    async def run() -> dict[str, bool | None]:
        who = project or world.project
        async with async_session_factory()() as session, project_tx(session, who):
            return await fields_present(
                session,
                who,
                fields,
                partition_id=partition,
                vector_field=world.item_space.vector_field,
                vector_table=world.item_space.vector_table if vectors else None,
            )

    return asyncio.run(run())


def _neighbour(conn: psycopg.Connection[Any]) -> uuid.UUID:
    other = new_project_row(conn)
    seed_items(conn, other, NEIGHBOUR_ITEMS)
    return other


def test_an_unasked_field_is_not_probed_and_no_field_means_no_answer(
    pg: PgDatabase, scratch_world: World
) -> None:
    assert _present(scratch_world, []) == {}
    found = _present(scratch_world, ['vlm_confidence', 'region_max_score', 'no_such_field'])
    assert found == {'vlm_confidence': None, 'region_max_score': None, 'no_such_field': None}


def test_detector_confidence_counts_only_the_projects_own_items(
    pg: PgDatabase, scratch_world: World
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = _neighbour(conn)
        conn.execute(
            'UPDATE item_state SET detector_confidence = 0.5 WHERE project_id = %s', (other,)
        )
    assert _present(scratch_world, ['detector_confidence']) == {'detector_confidence': False}
    assert _present(scratch_world, ['detector_confidence'], project=other, vectors=False) == {
        'detector_confidence': True
    }
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE item_state SET detector_confidence = 0.9 WHERE item_key = '
            '(SELECT min(item_key) FROM item_state WHERE project_id = %s)',
            (scratch_world.project,),
        )
    assert _present(scratch_world, ['detector_confidence']) == {'detector_confidence': True}


def test_confidence_is_present_only_on_items_a_review_queue_shows(
    pg: PgDatabase, scratch_world: World
) -> None:
    assert _present(scratch_world, ['confidence']) == {'confidence': True}
    for hide in ('class_validated = true', 'excluded = true', 'review_dismissed_at = now()'):
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE item_state SET class_validated = false, excluded = false, '
                'review_dismissed_at = NULL WHERE project_id = %s',
                (scratch_world.project,),
            )
            conn.execute(
                f'UPDATE item_state SET {hide} WHERE project_id = %s',
                (scratch_world.project,),
            )
        assert _present(scratch_world, ['confidence']) == {'confidence': False}, hide
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE item_state SET class_validated = false, excluded = false, '
            'review_dismissed_at = NULL, class_confidence = NULL WHERE project_id = %s',
            (scratch_world.project,),
        )
    assert _present(scratch_world, ['confidence']) == {'confidence': False}


def test_cluster_score_needs_a_serving_partition_with_a_scored_member_of_this_project(
    pg: PgDatabase, scratch_world: World
) -> None:
    assert _present(scratch_world, ['cluster_score']) == {'cluster_score': False}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        mine = make_partition(conn, scratch_world.project)
        other = _neighbour(conn)
        theirs = make_partition(conn, other)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key LIMIT 2',
                (scratch_world.project,),
            )
        ]
        [(other_key,)] = conn.execute(
            'SELECT min(item_key) FROM item_state WHERE project_id = %s', (other,)
        ).fetchall()
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, state, score) '
            "VALUES (%s, %s, %s, 'unassigned', NULL)",
            (mine, scratch_world.project, keys[0]),
        )
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, state, score) '
            "VALUES (%s, %s, %s, 'unassigned', 0.5)",
            (theirs, other, other_key),
        )
    # a member without a score, and another project's partition, do not count
    assert _present(scratch_world, ['cluster_score'], partition=mine) == {'cluster_score': False}
    assert _present(scratch_world, ['cluster_score'], partition=theirs) == {'cluster_score': False}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, state, score) '
            "VALUES (%s, %s, %s, 'unassigned', 0.25)",
            (mine, scratch_world.project, keys[1]),
        )
    assert _present(scratch_world, ['cluster_score'], partition=mine) == {'cluster_score': True}


def test_scores_and_probe_results_are_counted_per_kind_and_per_project(
    pg: PgDatabase, scratch_world: World
) -> None:
    fields = ['mistakenness_score', 'uniqueness_score', 'probe_pred_entropy', 'viz_x']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = _neighbour(conn)
        score_rows(conn, other)
        probe_rows(conn, other)
        projection_rows(conn, other)
    assert dict.fromkeys(fields, False) == _present(scratch_world, fields)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        score_rows(conn, scratch_world.project)
        conn.execute(
            "DELETE FROM item_scores WHERE project_id = %s AND kind = 'mistakenness'",
            (scratch_world.project,),
        )
        probe_rows(conn, scratch_world.project, every=3)
        projection_rows(conn, scratch_world.project)
    assert _present(scratch_world, fields) == {
        'mistakenness_score': False,
        'uniqueness_score': True,
        'probe_pred_entropy': True,
        'viz_x': True,
    }
    assert _present(scratch_world, fields, project=other, vectors=False) == dict.fromkeys(
        fields, True
    )


def test_the_item_vector_field_is_present_while_the_primary_table_holds_a_vector(
    pg: PgDatabase, scratch_world: World
) -> None:
    field = scratch_world.item_space.vector_field
    assert _present(scratch_world, [field]) == {field: True}
    assert _present(scratch_world, [field], vectors=False) == {field: False}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(f'DELETE FROM {scratch_world.item_space.vector_table}')
    assert _present(scratch_world, [field]) == {field: False}
