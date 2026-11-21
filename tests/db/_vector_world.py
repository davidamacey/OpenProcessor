"""A project with items, vectors in its item and box spaces and a box on each item.

Shared by the vector search and vector stream tests: ``search_world`` is a fixture of both (they list this
module in ``pytest_plugins``, which registers it for the whole session, so the fixture must not be
named ``world``: it would replace the ``world`` of ``_records_world`` in every other db test). The vector tables are made for real, a vector is stored for every item
but every fifth, and the tables are analysed so a plan is the one a project of that size gets.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import PlanSession, seed_items

from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.domain.embedding_spaces import Target
from src.services.projects import lifecycle
from src.services.projects.records import record_from_row
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from fixtures.postgres import PgDatabase

ROWS = 2000


@dataclass
class World:
    project: uuid.UUID
    item_space: SpaceRow
    box_space: SpaceRow
    dim: int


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
def search_world(pg: PgDatabase) -> World:
    """A project with ``ROWS`` items, a vector for every item but every fifth, and a box vector for each."""
    project = new_project()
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
        for table in ('item_state', 'items', 'box_state'):
            conn.execute(f'ANALYZE {table}')
    return World(project, item_space, box_space, item_space.dim)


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
