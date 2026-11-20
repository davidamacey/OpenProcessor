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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import PlanSession, seed_items
from sqlalchemy import text

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos import reindex_reads, vector_search, vectors
from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.db.repos.vectors import vector_literal
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target, VectorIndexSpec
from src.domain.item_filter import ItemFilter
from src.services.projects import lifecycle
from src.services.projects.records import record_from_row
from src.services.projects.store import run_repo
from src.services.vector_index import paths
from src.services.vector_index.build import build_index


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from fixtures.postgres import PgDatabase


@dataclass
class World:
    project: uuid.UUID
    item_space: SpaceRow
    box_space: SpaceRow
    dim: int


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

ROWS = 2000
LIMIT = 50
EXACT_WHERE = 's.class_id = 1'


class _More:
    """The result methods ``PlanSession``'s rows lack and the repository calls."""

    def __init__(self, rows: Any) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return self._rows.all()

    def scalar_one(self) -> Any:
        return self._rows.scalar_one()

    def one_or_none(self) -> Any:
        found = self._rows.all()
        return found[0] if found else None

    def scalar_one_or_none(self) -> Any:
        found = self.one_or_none()
        return None if found is None else next(iter(found._mapping.values()))


class _Session(PlanSession):
    async def execute(self, statement: Any, params: Any = None) -> Any:
        return _More(await super().execute(statement, params))


def _bare(table: str) -> str:
    return table.split('.', 1)[1]


def _new_project() -> uuid.UUID:
    slug = f'vs-{uuid.uuid4().hex[:8]}'

    async def _create() -> uuid.UUID:
        row = await run_repo('a test project', lifecycle.building_row_for(slug, display_name=slug))
        record = record_from_row(row)
        await lifecycle.create_vector_tables(record)
        assert record.id is not None
        return record.id

    return asyncio.run(_create())


def _space(project: uuid.UUID, target: Target) -> SpaceRow:
    async def _read() -> SpaceRow:
        spaces = await run_repo('read the spaces', list_spaces, project, target=target)
        return next(s for s in spaces if s.target == target.value)

    return asyncio.run(_read())


def _fill_vectors(conn: psycopg.Connection[Any], space: SpaceRow, source: str, key: str) -> None:
    """One random vector per subject; the ``WHERE`` keeps the subquery correlated, so it is drawn per row."""
    conn.execute(
        f'INSERT INTO {space.vector_table} (subject_key, project_id, input_rev, embedding) '
        f'SELECT {key}, x.project_id, 0, CAST(CAST(array(SELECT random()::real '
        f'FROM generate_series(1, {int(space.dim)}) WHERE x.project_id IS NOT NULL) AS vector({int(space.dim)})) '
        f'AS halfvec({int(space.dim)})) FROM {source} x'
    )


def _seed_boxes(conn: psycopg.Connection[Any], project: uuid.UUID) -> None:
    analyser = conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('detector', 'vs', '1', %s) "
        'ON CONFLICT DO NOTHING RETURNING analyser_id',
        ('d' * 64,),
    ).fetchone()
    found = (
        analyser or conn.execute("SELECT analyser_id FROM analysers WHERE name = 'vs'").fetchone()
    )
    assert found is not None
    analyser_id = found[0]
    conn.execute(
        'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, state) '
        "SELECT project_id, item_key, 'b1', %s, 1, '{0,0,1,1}', 'proposed' FROM item_state "
        'WHERE project_id = %s',
        (analyser_id, project),
    )
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, box_key, bbox, state, ordinal) '
        "SELECT project_id, item_key, box_id, box_key, bbox, 'accepted', 0 FROM region_boxes "
        'WHERE project_id = %s',
        (project,),
    )


@pytest.fixture
def world(pg: PgDatabase) -> World:
    """A project with ``ROWS`` items, a vector for every item but every fifth, and a box vector for each."""
    project = _new_project()
    item_space, box_space = _space(project, Target.ITEM), _space(project, Target.BOX)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, project, ROWS)
        _fill_vectors(
            conn, item_space, '(SELECT * FROM item_state WHERE item_key % 5 <> 0)', 'x.item_key'
        )
        _seed_boxes(conn, project)
        _fill_vectors(
            conn, box_space, '(SELECT * FROM box_state WHERE box_key % 5 <> 0)', 'x.box_key'
        )
        for space in (item_space, box_space):
            conn.execute(f'ANALYZE {space.vector_table}')
        conn.execute('ANALYZE box_state')
    return World(project, item_space, box_space, item_space.dim)


def _plan_run(
    pg: PgDatabase,
    call: Callable[[_Session], Coroutine[Any, Any, Any]],
    *,
    settings: tuple[str, ...] = ('enable_seqscan = off',),
) -> tuple[Any, list[str]]:
    """Run ``call`` on a session that EXPLAINs every statement; the planner settings are the test's."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for setting in settings:
            conn.execute(f'SET {setting}')
        session = _Session(conn)
        result = asyncio.run(call(session))
        return result, session.plans


def _no_scan_of(plans: list[str], table: str) -> None:
    for plan in plans:
        assert f'Seq Scan on {_bare(table)}' not in plan, plan


def test_the_exact_path_reads_the_filtered_rows_by_key_and_sorts_by_distance(
    pg: PgDatabase, world: World
) -> None:
    table = world.item_space.vector_table
    query = vector_literal([0.5] * world.dim)
    hits, plans = _plan_run(
        pg,
        lambda s: vector_search.search_exact(
            s,
            world.project,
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
    pg: PgDatabase, world: World
) -> None:
    table = world.box_space.vector_table
    hits, plans = _plan_run(
        pg,
        lambda s: vector_search.search_exact(
            s,
            world.project,
            target=Target.BOX,
            table=table,
            vector=vector_literal([0.5] * world.dim),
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


def test_the_index_path_uses_the_spaces_hnsw_index(pg: PgDatabase, world: World) -> None:
    table = world.item_space.vector_table
    asyncio.run(build_index(table, VectorIndexSpec()))
    settings = paths.scan_settings(paths.SearchPath.ITERATIVE, LIMIT)

    async def run(session: _Session) -> Any:
        await vector_search.apply_scan_settings(session, settings)
        return await vector_search.search_indexed(
            session,
            world.project,
            target=Target.ITEM,
            table=table,
            vector=vector_literal([0.5] * world.dim),
            where=EXACT_WHERE,
            params={},
            excluded_key=None,
            limit=LIMIT,
        )

    # sorting off: the order of the answer must come from the index, never from a sort of the join
    hits, plans = _plan_run(pg, run, settings=('enable_seqscan = off', 'enable_sort = off'))
    assert 'Index Scan using hv_' in plans[-1], plans[-1]
    assert 0 < len(hits) <= LIMIT


def test_the_counts_probe_the_vector_table_by_key_and_stop_at_their_cap(
    pg: PgDatabase, world: World
) -> None:
    table = world.item_space.vector_table

    async def run(session: _Session) -> tuple[int, int]:
        kept = await vector_search.count_filtered(
            session,
            world.project,
            target=Target.ITEM,
            table=table,
            where=EXACT_WHERE,
            params={},
            cap=100,
        )
        missing = await vector_search.count_unembedded(
            session,
            world.project,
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


def test_a_stored_vector_and_a_subject_are_read_by_their_unique_keys(
    pg: PgDatabase, world: World
) -> None:
    table = world.item_space.vector_table

    async def run(session: _Session) -> Any:
        crop = (
            await session.execute(
                text(
                    'SELECT crop_id FROM item_state WHERE project_id = :p AND item_key % 5 = 1 LIMIT 1'
                ),
                {'p': world.project},
            )
        ).scalar_one()
        subject = await vector_search.subject_of(session, world.project, crop, 'b1')
        assert subject is not None
        stored = await vector_search.stored_vector(session, table, subject.item_key)
        return subject, stored

    (subject, stored), plans = _plan_run(pg, run)
    assert stored is not None
    assert subject.box_key is not None
    for plan in plans[1:]:
        assert 'Seq Scan' not in plan, plan
        assert 'Index' in plan, plan


def test_the_embedding_state_filter_probes_the_vector_table_by_key(
    pg: PgDatabase, world: World
) -> None:
    table = world.item_space.vector_table
    scope = FilterScope(item_vector_table=table, item_space_id=world.item_space.id)
    sql = item_filter_sql(ItemFilter(embedding_state=['embedded', 'deferred']), scope)

    async def run(session: _Session) -> Any:
        return await session.execute(
            text(
                'SELECT s.item_key FROM item_state s WHERE s.project_id = :search_project '
                f'AND {sql.where} ORDER BY s.item_key LIMIT 50'
            ),
            {**sql.params, 'search_project': world.project},
        )

    _, plans = _plan_run(pg, run)
    _no_scan_of(plans, table)
    assert f'on {_bare(table)}' in plans[-1], plans[-1]


def test_a_search_under_another_projects_scope_reads_nothing(world: World) -> None:
    """Row security hides the vector rows and the item rows; the project predicate is also in the SQL."""
    other = _new_project()
    table = world.item_space.vector_table
    query = vector_literal([0.5] * world.dim)

    async def run(scope: uuid.UUID) -> tuple[int, list[Any]]:
        async with async_session_factory()() as session, project_tx(session, scope):
            kept = await vector_search.count_filtered(
                session,
                world.project,
                target=Target.ITEM,
                table=table,
                where='',
                params={},
                cap=10,
            )
            hits = await vector_search.search_exact(
                session,
                world.project,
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
    own_kept, own_hits = asyncio.run(run(world.project))
    assert own_kept == 10
    assert len(own_hits) == 10


# --- the statements of the vector writers (``src/db/repos/vectors.py``) ----------------------------


def test_the_writers_probe_and_delete_the_vector_table_by_its_primary_key(
    pg: PgDatabase, world: World
) -> None:
    """``has_current_vector`` and the delete that ``replace_vectors`` runs hold no sequential scan."""
    table = world.item_space.vector_table
    space = world.item_space
    lock_key = int(table.split('.', 1)[1].split('_')[0].removeprefix('v'))

    _, plans = _plan_run(
        pg, lambda s: vectors.has_current_vector(s, lock_key, space, 3, 0), settings=()
    )
    assert f'Index Scan using {_bare(table)}_pkey' in plans[-1], plans[-1]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        delete = '\n'.join(
            r[0]
            for r in conn.execute(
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
            for r in conn.execute(
                'EXPLAIN '
                + vectors.delete_gaps_sql()
                .replace(':space', '%s')
                .replace('CAST(:keys AS bigint[])', '%s'),
                (space.id, [3, 4, 5]),
            )
        )
    assert 'pk_vector_gaps' in gaps, gaps


def test_the_box_revision_read_probes_box_state_and_item_state_by_key(
    pg: PgDatabase, world: World
) -> None:
    """The read of ``replace_box_vectors`` follows the keys it is given: no scan of ``box_state``."""

    async def run(session: _Session) -> Any:
        return await session.execute(
            text(vectors.box_revisions_sql()), {'keys': [1, 2, 3], 'project': world.project}
        )

    _, plans = _plan_run(pg, run, settings=('enable_seqscan = off',))
    assert 'Seq Scan on box_state' not in plans[-1], plans[-1]
    assert 'Seq Scan on item_state' not in plans[-1], plans[-1]
    assert 'pk_item_state' in plans[-1], plans[-1]


# --- what the re-index job reads from the record (``src/db/repos/reindex_reads.py``) ---------------


@pytest.mark.parametrize(
    ('target', 'index'),
    [
        (Target.ITEM, 'pk_item_state'),
        (Target.BOX, 'ix_box_state_box_key'),
        (Target.FRAME, 'ix_photos_project_photo'),
    ],
)
def test_a_reindex_page_walks_the_subject_keys_by_index_and_a_backfill_probes_the_vector_key(
    pg: PgDatabase, world: World, target: Target, index: str
) -> None:
    space = world.box_space if target is Target.BOX else world.item_space
    table = space.vector_table
    sql = reindex_reads.page_sql(target, table, missing_only=True)
    params: dict[str, Any] = {'project': world.project, 'after': 0, 'limit': 64}
    if target is Target.BOX:
        params['states'] = list(reindex_reads.EMBEDDED_BOX_STATES)

    async def run(session: _Session) -> Any:
        return await session.execute(text(sql), params)

    _, plans = _plan_run(pg, run)
    plan = plans[-1]
    assert f'Index Scan using {index}' in plan or f'Index Only Scan using {index}' in plan, plan
    assert 'Sort' not in plan, plan  # key order comes from the index
    assert f'{_bare(table)}_pkey' in plan, plan  # the backfill's NOT EXISTS probes the primary key


def test_the_reindex_guards_and_totals_read_by_key_and_summary(
    pg: PgDatabase, world: World
) -> None:
    async def run(session: _Session) -> Any:
        for target in (Target.ITEM, Target.BOX, Target.FRAME):
            params: dict[str, Any] = {'project': world.project, 'keys': [1, 2, 3]}
            if target is Target.BOX:
                params['states'] = list(reindex_reads.EMBEDDED_BOX_STATES)
            await session.execute(text(reindex_reads.revisions_sql(target)), params)
            totals = {k: v for k, v in params.items() if k != 'keys'}
            await session.execute(text(reindex_reads.total_sql(target)), totals)
        await session.execute(
            text(reindex_reads.by_keys_sql(Target.ITEM)),
            {'project': world.project, 'keys': [1, 2, 3]},
        )

    _, plans = _plan_run(pg, run)
    for plan in plans:
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'Seq Scan on box_state' not in plan, plan
