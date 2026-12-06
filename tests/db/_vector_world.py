"""A project of ``ROWS`` items, vectors in its item and box spaces and a box on each item.

Shared by the vector search, vector stream and near-duplicate plan tests: ``search_world`` is a fixture of
all of them (they list this module in ``pytest_plugins``, which registers it for the whole session, so
the fixture must not be named ``world``: it would replace the ``world`` of ``_records_world`` in every
other db test). It is built once per module (a test module must not list ``pg_registry``: that fixture
truncates the projects before every test). The vector tables are made for real, a vector is stored for
every item but every fifth, another project's items sit beside them, and the tables are analysed, so a
plan is the one a project of that size gets; no planner setting is changed.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import PlanSession, new_project as new_project_row, seed_items
from _plan_seed import photos_only
from sqlalchemy.orm import Session

from src.db import engine as db_engine
from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces.catalog import sync_catalog
from src.services.projects import lifecycle
from src.services.projects.records import record_from_row
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator

    from fixtures.postgres import PgDatabase

ROWS = 100_000
NEIGHBOUR_ROWS = 50_000
NEIGHBOUR_PHOTOS = 250_000
POOL = 1000
SCRATCH_ROWS = 2000
LATE_ROWS = 30_000


@dataclass
class World:
    project: uuid.UUID
    item_space: SpaceRow
    box_space: SpaceRow
    dim: int


def sync_spaces_catalog(pg: PgDatabase) -> None:
    """A project create writes its default spaces against the shipped encoder catalog: a test that makes
    a project without ``search_world`` or ``pg_registry`` before it calls this first."""
    with Session(pg.engine('app')) as session:
        sync_catalog(session)


@contextmanager
def service_env(pg: PgDatabase) -> Iterator[None]:
    """What ``pg_env`` and ``bound_async_engine`` give a test, for a fixture that lives longer than one
    test: the settings of ``pg`` and a bound ``NullPool`` engine, with the spaces catalog synced."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in pg.environ().items():
            patch.setenv(name, value)
        engine = db_engine.new_task_async_engine('op-test')
        try:
            with db_engine.bind_async_engine(engine):
                sync_spaces_catalog(pg)
                yield
        finally:
            engine.sync_engine.dispose()
            for cached in list(db_engine._engines.values()):  # test-only cache reset
                (cached.sync_engine if hasattr(cached, 'sync_engine') else cached).dispose()
            db_engine._engines.clear()


def new_project() -> uuid.UUID:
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


def fill_vectors(conn: psycopg.Connection[Any], space: SpaceRow, source: str, key: str) -> None:
    """One vector per subject of ``source``, each the sum of two of ``POOL`` random vectors (the pair
    is picked by the key), so a hundred thousand distinct vectors cost two joins, not a random
    number per dimension per row."""
    dim = int(space.dim)
    conn.execute('DROP TABLE IF EXISTS vector_pool')
    conn.execute(
        'CREATE TEMP TABLE vector_pool AS SELECT g AS i, CAST(array(SELECT random()::real '
        f'FROM generate_series(1, {dim}) WHERE g IS NOT NULL) AS vector({dim})) AS v '
        f'FROM generate_series(0, {POOL - 1}) g'
    )
    conn.execute(
        f'INSERT INTO {space.vector_table} (subject_key, project_id, input_rev, embedding) '
        f'SELECT {key}, x.project_id, 0, CAST(a.v + b.v AS halfvec({dim})) FROM {source} x '
        f'JOIN vector_pool a ON a.i = {key} % {POOL} '
        f'JOIN vector_pool b ON b.i = ({key} / {POOL}) % {POOL}'
    )
    conn.execute('DROP TABLE vector_pool')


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


def _fill_world(
    pg: PgDatabase,
    project: uuid.UUID,
    rows: int,
    *,
    neighbour: bool = False,
    neighbour_first: bool = False,
) -> World:
    """``rows`` items of ``project``, a vector for every item but every fifth, a box and a box vector
    for each; the project's spaces are read after the seed, the tables analysed.

    ``neighbour_first`` seeds the other project's items BEFORE the project's: the project's keys are then
    the later ones, as those of a project created after another are, and a walk of a global key that
    filters by project reads the neighbour's whole range first. The vectors are then the project's only
    (a neighbour has no spaces here)."""
    item_space, box_space = _space(project, Target.ITEM), _space(project, Target.BOX)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        if neighbour_first:
            other = new_project_row(conn)
            seed_items(conn, other, NEIGHBOUR_ROWS)
            photos_only(conn, other, NEIGHBOUR_PHOTOS)
        seed_items(conn, project, rows)
        if neighbour:  # after the project, so its keys come first, as the plan tests were written
            other = new_project_row(conn)
            seed_items(conn, other, NEIGHBOUR_ROWS)
            photos_only(conn, other, NEIGHBOUR_PHOTOS)
        mine = f"project_id = '{project}' AND " if neighbour_first else ''
        fill_vectors(
            conn,
            item_space,
            f'(SELECT * FROM item_state WHERE {mine}item_key % 5 <> 0)',
            'x.item_key',
        )
        _seed_boxes(conn, project)
        fill_vectors(
            conn, box_space, f'(SELECT * FROM box_state WHERE {mine}box_key % 5 <> 0)', 'x.box_key'
        )
        for space in (item_space, box_space):
            conn.execute(f'ANALYZE {space.vector_table}')
        for table in ('photos', 'item_state', 'items', 'box_state', 'region_boxes'):
            conn.execute(f'ANALYZE {table}')
    return World(project, item_space, box_space, item_space.dim)


@pytest.fixture(scope='module')
def search_world(pg: PgDatabase) -> World:
    """A project with ``ROWS`` items, a vector for every item but every fifth, and a box vector for
    each; ``NEIGHBOUR_ROWS`` items of another project sit in the same tables. No test of a module
    changes its rows: a test that does asks for ``scratch_world``."""
    with service_env(pg):
        return _fill_world(pg, new_project(), ROWS, neighbour=True)


@pytest.fixture(scope='module')
def late_world(pg: PgDatabase) -> World:
    """A project of ``LATE_ROWS`` items created AFTER another project's (its keys are the later ones), with
    the vector tables vacuumed as a live table is, so an index-only scan sees the visibility map."""
    with service_env(pg):
        world = _fill_world(pg, new_project(), LATE_ROWS, neighbour_first=True)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            for space in (world.item_space, world.box_space):
                conn.execute(f'VACUUM ANALYZE {space.vector_table}')
        return world


@pytest.fixture
def scratch_world(pg: PgDatabase, bound_async_engine: object) -> World:
    """``SCRATCH_ROWS`` items shaped like ``search_world``'s, made for one test that changes them."""
    sync_spaces_catalog(pg)
    return _fill_world(pg, new_project(), SCRATCH_ROWS)


# --- the plan runner of the vector plan tests ------------------------------------------------------


class _More:
    """The result methods ``PlanSession``'s rows lack and the repository calls."""

    def __init__(self, rows: Any) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)

    def all(self) -> list[Any]:
        return self._rows.all()

    def scalar_one(self) -> Any:
        return self._rows.scalar_one()

    def one(self) -> tuple[Any, ...]:
        """The only row, as a tuple of its values (what a SQLAlchemy ``Row`` unpacks to)."""
        [found] = self._rows.tuples
        return tuple(found)

    def one_or_none(self) -> Any:
        found = self._rows.all()
        return found[0] if found else None

    def scalar_one_or_none(self) -> Any:
        found = self.one_or_none()
        return None if found is None else next(iter(found._mapping.values()))


class _Session(PlanSession):
    async def execute(self, statement: Any, params: Any = None) -> Any:
        return _More(await super().execute(statement, params))

    async def scalar(self, statement: Any, params: Any = None) -> Any:
        """``AsyncSession.scalar`` of an entity select: the first row, or ``None``."""
        return next(iter(await super().execute(statement, params)), None)

    async def scalars(self, statement: Any, params: Any = None) -> Any:
        """``AsyncSession.scalars``: the rows of an entity select (every column) as they are."""
        return list(await super().execute(statement, params))


def _bare(table: str) -> str:
    return table.split('.', 1)[1]


def _plan_run(
    pg: PgDatabase, call: Callable[[_Session], Coroutine[Any, Any, Any]]
) -> tuple[Any, list[str]]:
    """Run ``call`` on a session that EXPLAINs every statement; the planner is left as it is."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        session = _Session(conn)
        result = asyncio.run(call(session))
        return result, session.plans


def _no_scan_of(plans: list[str], table: str) -> None:
    for plan in plans:
        assert f'Seq Scan on {_bare(table)}' not in plan, plan
