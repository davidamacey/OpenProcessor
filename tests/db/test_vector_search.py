"""The statements of a filtered vector search hold an index plan (15a section 6.4, 15b round 4).

Each statement of ``src/db/repos/vector_search.py`` runs for real on a project of items whose vectors
sit in the project's own tables, and its ``EXPLAIN`` is read (the pattern of ``test_events_cursor.py``
and ``test_item_reads.py``, with the planner set as they set it so a plan that could use an index
must). Pass rule: the exact path reads the filtered rows through the vector table's primary key,
holds no sequential scan of the vector table and sorts by distance; the index path shows
``Index Scan using hv_*``; the counts and the stored-vector reads probe by key. A last test proves a
search under another project's scope reads nothing (row security; the predicate is written out too).
Recall and latency at a million vectors belong to the speed benchmark, not here.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from _vector_world import World, _bare, _no_scan_of, _plan_run, _Session, new_project
from sqlalchemy import text

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos import reindex_reads, vector_search, vectors
from src.db.repos.vectors import vector_literal
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target, VectorIndexSpec
from src.domain.item_filter import ItemFilter
from src.services.vector_index import paths, statements
from src.services.vector_index.build import build_index


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase


pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

LIMIT = 50
EXACT_WHERE = 's.class_id = 1'


def test_the_exact_path_reads_the_filtered_rows_by_key_and_sorts_by_distance(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.item_space.vector_table
    query = vector_literal([0.5] * search_world.dim)
    hits, plans = _plan_run(
        pg,
        lambda s: vector_search.search_exact(
            s,
            search_world.project,
            target=Target.ITEM,
            table=table,
            vector=query,
            where=EXACT_WHERE,
            params={},
            excluded_key=None,
            limit=LIMIT,
        ),
    )
    plan = plans[-1]
    _no_scan_of(plans, table)
    assert f'Index Scan using {_bare(table)}_pkey on {_bare(table)}' in plan, plan
    assert 'Sort' in plan, plan
    assert 'Index Scan using hv_' not in plan, plan
    assert len(hits) == LIMIT
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_the_exact_path_of_a_box_space_joins_box_state_and_reads_the_box_table_by_key(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.box_space.vector_table
    hits, plans = _plan_run(
        pg,
        lambda s: vector_search.search_exact(
            s,
            search_world.project,
            target=Target.BOX,
            table=table,
            vector=vector_literal([0.5] * search_world.dim),
            where=EXACT_WHERE,
            params={},
            excluded_key=None,
            limit=LIMIT,
        ),
    )
    _no_scan_of(plans, table)
    assert 'box_state' in plans[-1], plans[-1]
    assert f'Index Scan using {_bare(table)}_pkey on {_bare(table)}' in plans[-1], plans[-1]
    assert len(hits) == LIMIT
    assert {h.box_id for h in hits} == {'b1'}


def test_the_index_path_uses_the_spaces_hnsw_index(pg: PgDatabase, search_world: World) -> None:
    """pgvector uses an HNSW index for ``ORDER BY embedding <=> q LIMIT n`` with the operator class of
    the distance (``halfvec_cosine_ops`` for ``<=>``); a ``WHERE`` is applied to its candidates
    (pgvector 0.8.7, the version the compose files pin: README, "Querying", "Filtering" and
    "Troubleshooting: Why isn't a query using an index?", https://github.com/pgvector/pgvector#readme:
    the query needs an ``ORDER BY`` on the distance operator and a ``LIMIT``; on a small table a table
    scan may be faster, which is why the table holds a hundred thousand rows). The index is built with
    the smallest ``m`` and ``ef_construction`` pgvector accepts (``ef_construction >= 2 * m``; the plan
    does not depend on them, a build at the product's 128 over a hundred thousand 1024-dimension
    vectors takes minutes) and dropped again, so the other tests of the module read the table without
    it. No planner option is set."""
    table = search_world.item_space.vector_table
    asyncio.run(build_index(table, VectorIndexSpec(m=4, ef_construction=8)))
    settings = paths.scan_settings(paths.SearchPath.ITERATIVE, LIMIT)

    async def run(session: _Session) -> Any:
        await vector_search.apply_scan_settings(session, settings)
        return await vector_search.search_indexed(
            session,
            search_world.project,
            target=Target.ITEM,
            table=table,
            vector=vector_literal([0.5] * search_world.dim),
            where=EXACT_WHERE,
            params={},
            excluded_key=None,
            limit=LIMIT,
        )

    try:
        hits, plans = _plan_run(pg, run)
    finally:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(statements.drop_index_statement(table))
    assert 'Index Scan using hv_' in plans[-1], plans[-1]
    assert 'Sort' not in plans[-1], plans[-1]  # the order of the answer comes from the index
    assert 0 < len(hits) <= LIMIT


def test_the_counts_probe_the_vector_table_by_key_and_stop_at_their_cap(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.item_space.vector_table

    async def run(session: _Session) -> tuple[int, int]:
        kept = await vector_search.count_filtered(
            session,
            search_world.project,
            target=Target.ITEM,
            table=table,
            where=EXACT_WHERE,
            params={},
            cap=100,
        )
        missing = await vector_search.count_unembedded(
            session,
            search_world.project,
            target=Target.ITEM,
            table=table,
            where='',
            params={},
            cap=100,
        )
        return kept, missing

    (kept, missing), plans = _plan_run(pg, run)
    _no_scan_of(plans, table)
    for plan in plans:
        assert 'Limit' in plan, plan  # the cap is a LIMIT inside the count
        assert 'Index' in plan, plan
    assert (kept, missing) == (100, 100)  # 400 and 400 rows qualify; each count stops at the cap


def test_the_box_space_unembedded_count_probes_boxes_and_vectors_by_key(
    pg: PgDatabase, search_world: World
) -> None:
    """The items with no searchable box: each item of the project is asked for a box by the
    ``(item_key, box_id)`` key and the box's vector by the vector table's primary key; the count
    stops at its cap."""
    table = search_world.box_space.vector_table

    async def run(session: _Session) -> int:
        return await vector_search.count_unembedded(
            session,
            search_world.project,
            target=Target.BOX,
            table=table,
            where='',
            params={},
            cap=100,
        )

    missing, plans = _plan_run(pg, run)
    _no_scan_of(plans, table)
    _no_scan_of(plans, 'public.box_state')
    for plan in plans:
        assert 'Limit' in plan, plan  # the cap is a LIMIT inside the count
        assert 'uq_box_state_item_box' in plan, plan
    assert missing == 100  # a fifth of the items have no vectored box; the count stops at the cap


def test_a_stored_vector_and_a_subject_are_read_by_their_unique_keys(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.item_space.vector_table

    async def run(session: _Session) -> Any:
        crop = (
            await session.execute(
                text(
                    'SELECT crop_id FROM item_state WHERE project_id = :p AND item_key % 5 = 1 LIMIT 1'
                ),
                {'p': search_world.project},
            )
        ).scalar_one()
        subject = await vector_search.subject_of(session, search_world.project, crop, 'b1')
        assert subject is not None
        stored = await vector_search.stored_vector(session, table, subject.item_key)
        return subject, stored

    (subject, stored), plans = _plan_run(pg, run)
    assert stored is not None
    assert subject.box_key is not None
    assert len(subject.cache_key) == 12  # the photo's content key rides on the same read
    for plan in plans[1:]:
        assert 'Seq Scan' not in plan, plan
        assert 'Index' in plan, plan


def test_the_embedding_state_filter_probes_the_vector_table_by_key(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.item_space.vector_table
    scope = FilterScope(item_vector_table=table, item_space_id=search_world.item_space.id)
    sql = item_filter_sql(ItemFilter(embedding_state=['embedded', 'deferred']), scope)

    async def run(session: _Session) -> Any:
        return await session.execute(
            text(
                'SELECT s.item_key FROM item_state s WHERE s.project_id = :search_project '
                f'AND {sql.where} ORDER BY s.item_key LIMIT 50'
            ),
            {**sql.params, 'search_project': search_world.project},
        )

    _, plans = _plan_run(pg, run)
    _no_scan_of(plans, table)
    assert f'on {_bare(table)}' in plans[-1], plans[-1]


def test_a_search_under_another_projects_scope_reads_nothing(search_world: World) -> None:
    """Row security hides the vector rows and the item rows; the project predicate is also in the SQL."""
    other = new_project()
    table = search_world.item_space.vector_table
    query = vector_literal([0.5] * search_world.dim)

    async def run(scope: uuid.UUID) -> tuple[int, list[Any]]:
        async with async_session_factory()() as session, project_tx(session, scope):
            kept = await vector_search.count_filtered(
                session,
                search_world.project,
                target=Target.ITEM,
                table=table,
                where='',
                params={},
                cap=10,
            )
            hits = await vector_search.search_exact(
                session,
                search_world.project,
                target=Target.ITEM,
                table=table,
                vector=query,
                where='',
                params={},
                excluded_key=None,
                limit=10,
            )
            return kept, hits

    assert asyncio.run(run(other)) == (0, [])
    own_kept, own_hits = asyncio.run(run(search_world.project))
    assert own_kept == 10
    assert len(own_hits) == 10


# --- the statements of the vector writers (``src/db/repos/vectors.py``) ----------------------------


def test_the_writers_probe_and_delete_the_vector_table_by_its_primary_key(
    pg: PgDatabase, search_world: World
) -> None:
    """``has_current_vector`` and the delete that ``replace_vectors`` runs hold no sequential scan."""
    table = search_world.item_space.vector_table
    space = search_world.item_space
    lock_key = int(table.split('.', 1)[1].split('_')[0].removeprefix('v'))

    _, plans = _plan_run(pg, lambda s: vectors.has_current_vector(s, lock_key, space, 3, 0))
    assert f'Index Scan using {_bare(table)}_pkey' in plans[-1], plans[-1]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        delete = '\n'.join(
            r[0]
            for r in app_explain(
                conn,
                'EXPLAIN '
                + vectors.delete_by_keys_sql(table).replace('CAST(:keys AS bigint[])', '%s'),
                ([3, 4, 5],),
            )
        )
    assert f'Index Scan using {_bare(table)}_pkey' in delete or 'Bitmap' in delete, delete
    assert f'Seq Scan on {_bare(table)}' not in delete, delete
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        gaps = '\n'.join(
            r[0]
            for r in app_explain(
                conn,
                'EXPLAIN '
                + vectors.delete_gaps_sql()
                .replace(':space', '%s')
                .replace('CAST(:keys AS bigint[])', '%s'),
                (space.id, [3, 4, 5]),
            )
        )
    assert 'pk_vector_gaps' in gaps, gaps


def test_the_box_revision_read_probes_box_state_and_item_state_by_key(
    pg: PgDatabase, search_world: World
) -> None:
    """The read of ``replace_box_vectors`` follows the keys it is given: no scan of ``box_state``."""

    async def run(session: _Session) -> Any:
        return await session.execute(
            text(vectors.box_revisions_sql()), {'keys': [1, 2, 3], 'project': search_world.project}
        )

    _, plans = _plan_run(pg, run)
    assert 'Seq Scan on box_state' not in plans[-1], plans[-1]
    assert 'Seq Scan on item_state' not in plans[-1], plans[-1]
    assert 'pk_item_state' in plans[-1], plans[-1]


def test_clearing_the_box_vectors_of_items_finds_the_boxes_by_item_and_the_vectors_by_key(
    pg: PgDatabase, search_world: World
) -> None:
    """The refresh of an edited photo deletes the box vectors of the items a claim holds
    (``ingest_refresh.clear_held_box_vectors``)."""
    table = search_world.box_space.vector_table
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(
            r[0]
            for r in app_explain(
                conn,
                'EXPLAIN '
                + vectors.delete_box_vectors_of_items_sql(table).replace(
                    'CAST(:items AS bigint[])', '%s'
                ),
                ([3, 4, 5],),
            )
        )
    assert 'uq_region_boxes_item_box' in plan, plan
    assert f'{_bare(table)}_pkey' in plan, plan
    assert f'Seq Scan on {_bare(table)}' not in plan, plan
    assert 'Seq Scan on region_boxes' not in plan, plan


# --- what the re-index job reads from the record (``src/db/repos/reindex_reads.py``) ---------------
# ``limit`` 1 is ``switch.has_missing``; with ``skip_gapped`` it is the ``op.periodic.embedding_backfill`` tick's check of
# each non-primary space: the same walk (it probes the vector key and stops at the first hole; with no hole it walks the
# project's whole key range once per tick) with one more probe, of ``pk_vector_gaps``.


@pytest.mark.parametrize(
    ('target', 'index'),
    [
        (Target.ITEM, 'pk_item_state'),
        (Target.BOX, 'ix_box_state_box_key'),
        (Target.FRAME, 'ix_photos_project_photo'),
    ],
)
@pytest.mark.parametrize(
    ('limit', 'skip_gapped'),
    [(64, False), (1, False), (1, True)],
    ids=['a_page', 'the_switch_check_for_a_hole', 'the_beat_check_past_the_gaps'],
)
def test_a_reindex_page_walks_the_subject_keys_by_index_and_a_backfill_probes_the_vector_key(
    pg: PgDatabase, search_world: World, target: Target, index: str, limit: int, skip_gapped: bool
) -> None:
    space = search_world.box_space if target is Target.BOX else search_world.item_space
    table = space.vector_table
    sql = reindex_reads.page_sql(target, table, missing_only=True, skip_gapped=skip_gapped)
    params: dict[str, Any] = {'project': search_world.project, 'after': 0, 'limit': limit}
    if skip_gapped:
        params['space'] = space.id
    if target is Target.BOX:
        params['states'] = list(reindex_reads.EMBEDDED_BOX_STATES)

    async def run(session: _Session) -> Any:
        return await session.execute(text(sql), params)

    _, plans = _plan_run(pg, run)
    plan = plans[-1]
    assert f'Index Scan using {index}' in plan or f'Index Only Scan using {index}' in plan, plan
    assert 'Sort' not in plan, plan  # key order comes from the index
    assert f'{_bare(table)}_pkey' in plan, plan  # the backfill's NOT EXISTS probes the primary key
    if skip_gapped:
        assert 'pk_vector_gaps' in plan, plan  # the gap probe is by the space and the subject
        assert 'Seq Scan on vector_gaps' not in plan, plan


def test_the_reindex_guards_and_totals_read_by_key_and_summary(
    pg: PgDatabase, search_world: World
) -> None:
    async def run(session: _Session) -> Any:
        for target in (Target.ITEM, Target.BOX, Target.FRAME):
            params: dict[str, Any] = {'project': search_world.project, 'keys': [1, 2, 3]}
            if target is Target.BOX:
                params['states'] = list(reindex_reads.EMBEDDED_BOX_STATES)
            await session.execute(text(reindex_reads.revisions_sql(target)), params)
            totals = {k: v for k, v in params.items() if k != 'keys'}
            await session.execute(text(reindex_reads.total_sql(target)), totals)
        await session.execute(
            text(reindex_reads.by_keys_sql(Target.ITEM)),
            {'project': search_world.project, 'keys': [1, 2, 3]},
        )

    _, plans = _plan_run(pg, run)
    for plan in plans:
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'Seq Scan on box_state' not in plan, plan


def test_a_box_space_counts_the_items_with_no_searchable_box(
    pg: PgDatabase, scratch_world: World
) -> None:
    """The ``unembedded_in_scope`` of a box search is a count of items: those with no box that has a
    vector, among them an item with no box at all. The statement reads the box and vector tables by
    key."""
    table = scratch_world.box_space.vector_table
    unsearchable = (
        'SELECT count(*) FROM item_state s WHERE s.project_id = %s AND NOT EXISTS ('
        f'SELECT 1 FROM box_state b JOIN {table} v ON v.subject_key = b.box_key '
        'WHERE b.item_key = s.item_key)'
    )

    def expected(conn: psycopg.Connection[Any]) -> int:
        row = conn.execute(unsearchable, (scratch_world.project,)).fetchone()
        assert row is not None
        return int(row[0])

    async def count(session: _Session) -> int:
        return await vector_search.count_unembedded(
            session,
            scratch_world.project,
            target=Target.BOX,
            table=table,
            where='',
            params={},
            cap=10_000,
        )

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        before = expected(conn)
        assert before > 0  # every fifth box has no vector
        # an item whose box has a vector, and then no box at all
        conn.execute(
            f'DELETE FROM box_state WHERE box_key = (SELECT min(b.box_key) FROM box_state b '
            f'JOIN {table} v ON v.subject_key = b.box_key WHERE b.project_id = %s)',
            (scratch_world.project,),
        )
        after = expected(conn)
        assert after == before + 1

    counted, plans = _plan_run(pg, count)
    assert counted == after
    assert 'Seq Scan on box_state' not in plans[-1], plans[-1]
