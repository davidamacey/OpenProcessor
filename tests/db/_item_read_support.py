"""A small project of items for the object-list plan tests, and the hook for the gate's big one.

If ``OP_CH2_SEED_PROJECT`` names a project, the tests read that project's tables as they are (no
set-up, no clean-up, planner settings untouched). Otherwise they build :data:`ROWS` items of their
own, at a size where an index is the right plan (:data:`PLAN_ROWS` beside another project's rows
of the same size), with the planner left at its defaults.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import psycopg.errors
from fixtures.seed_cache import Seed
from sqlalchemy.exc import DBAPIError


if TYPE_CHECKING:
    from collections.abc import Sequence


ROWS = 3000
PLAN_ROWS = 100_000
CLASSES = 5


def seeded_project(conn: psycopg.Connection[Any]) -> uuid.UUID | None:
    """The id of the project the gate seeded (``OP_CH2_SEED_PROJECT`` is its slug), or ``None``."""
    slug = os.environ.get('OP_CH2_SEED_PROJECT')
    if not slug:
        return None
    row = conn.execute('SELECT id FROM projects WHERE slug = %s', (slug,)).fetchone()
    assert row, f'OP_CH2_SEED_PROJECT names no project: {slug}'
    return row[0]


def new_project(conn: psycopg.Connection[Any]) -> uuid.UUID:
    project, slug = uuid.uuid4(), f'rd-{uuid.uuid4().hex[:8]}'
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug),
    )
    return project


def seed_items(
    conn: psycopg.Connection[Any], project: uuid.UUID, rows: int = ROWS, *, ranks: int = 1
) -> None:
    """``rows`` photos with one item each: five classes, half validated, a seventh without a
    confidence, distinct update times; ``ranks`` distinct crop ranks (1 for all by default)."""
    seed_photos(conn, [project], rows)
    seed_item_rows(conn, project, ranks=ranks)


def seed_photos(conn: psycopg.Connection[Any], projects: Sequence[uuid.UUID], rows: int) -> None:
    """``rows`` photos for each project, inserted in turn (project 1, project 2, project 1, ...), so
    the projects' keys mix as they do in a deployment that ingests into several projects at once."""
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source) SELECT (%s::uuid[])[1 + g %% %s], gen_random_uuid(), '
        "decode(repeat('00', 16), 'hex'), 'k' || g, 1, 1, 1, 1, 'x', 'camera' "
        'FROM generate_series(1, %s) g',
        (list(projects), len(projects), rows * len(projects)),
    )


def seed_item_rows(conn: psycopg.Connection[Any], project: uuid.UUID, *, ranks: int = 1) -> None:
    """One item, with its state and the summary, for each photo the project already has. The three
    values ``items`` copies (``created_at``, ``sort_area``, ``sort_rank``) are written first and
    ``item_state`` takes them from the item, as ``store_states`` keeps them equal (15a 2.3)."""
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id, created_at, sort_area, sort_rank) '
        'SELECT project_id, photo_key, gen_random_uuid(), '
        "now() - (photo_key || ' seconds')::interval, random(), 1 + photo_key %% %s "
        'FROM photos WHERE project_id = %s',
        (ranks, project),
    )
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, class_id, class_validated, class_confidence, '
        'region_revision, created_at, updated_at) '
        "SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, '{0,0,1,1}', i.sort_area, i.sort_rank, "
        "'detector', 0, (i.item_key %% %s)::int, i.item_key %% 2 = 0, "
        'CASE WHEN i.item_key %% 7 = 0 THEN NULL ELSE random() END, 0, '
        "i.created_at, now() - (i.item_key || ' seconds')::interval "
        'FROM items i WHERE i.project_id = %s',
        (CLASSES, project),
    )
    fill_item_summary(conn, project)
    # vacuumed as a live table is, so an index-only scan sees the visibility map
    conn.execute('VACUUM ANALYZE item_state')
    conn.execute('VACUUM ANALYZE items')


def sorted_rows(plan: str) -> int:
    """The largest row estimate of a Sort node in ``plan`` (0 with none): a page's own top-N
    re-sort is small, a sort of a large table is what a plan test must refuse."""
    return max((int(n) for n in re.findall(r'Sort  \(cost=[\d.]+ rows=(\d+)', plan)), default=0)


def seed_plan_world(conn: psycopg.Connection[Any], *, detector_scored: bool = False) -> uuid.UUID:
    """A project of :data:`PLAN_ROWS` items among another project's rows of the same size, the
    shape a plan test reads at: a project filter is selective, so an index is the right plan.
    ``detector_scored`` gives both projects' items a detector confidence and class name, all but a
    hundredth (the walk's missing segment): a project that runs a detector looks like this, and the column's
    statistics then describe each project rather than one scored beside one unscored."""
    other = new_project(conn)
    seed_items(conn, other, PLAN_ROWS)
    project = new_project(conn)
    seed_items(conn, project, PLAN_ROWS)
    # a person labelled the validated half and a model the rest: the sources a filter names
    conn.execute(
        "UPDATE item_state SET label_source = CASE WHEN class_validated THEN 'human' ELSE 'vlm' END "
        'WHERE project_id = %s',
        (project,),
    )
    if detector_scored:
        conn.execute(
            'UPDATE item_state SET detector_confidence = random() '
            'WHERE project_id IN (%s, %s) AND item_key %% 100 <> 0',
            (project, other),
        )
        conn.execute(
            "UPDATE item_state SET detector_class_name = 'c' || (item_key %% 5) "
            'WHERE project_id IN (%s, %s) AND item_key %% 100 <> 0',
            (project, other),
        )
    fill_item_summary(conn, project)
    conn.execute('VACUUM ANALYZE item_state')
    return project


def plan_world_seed(conn: psycopg.Connection[Any]) -> dict[str, str]:
    """The recipe of :data:`PLAN_WORLD_SEED`: :func:`seed_plan_world` with its defaults, the project as handle."""
    return {'project': str(seed_plan_world(conn))}


PLAN_WORLD_SEED = Seed(
    plan_world_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'sum_items')
)
"""The one seed of the plan world. The cache keys a seed by its recipe function, so a module that reads this world
as it is sets ``PG_SEED = PLAN_WORLD_SEED``, and one that adds rows of its own sets
``PG_SEED = Seed(_extras, on=PLAN_WORLD_SEED)``: the 100,000 items beside another project's are built once."""


def fill_item_summary(conn: psycopg.Connection[Any], project: uuid.UUID) -> None:
    """``sum_items`` as the write path leaves it for the project's ``item_state`` rows. The seed
    writes the rows directly, so it states the summary itself; call it again after a test changes a
    flag a summary key reads (holdout, excluded, class)."""
    conn.execute('DELETE FROM sum_items WHERE project_id = %s', (project,))
    conn.execute(
        'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
        "class_validated, excluded, holdout, n) SELECT project_id, 'camera', coalesce(class_id, -1), "
        "coalesce(class_source, ''), coalesce(label_source, ''), class_validated, excluded, "
        'holdout, count(*) FROM item_state WHERE project_id = %s GROUP BY 1, 2, 3, 4, 5, 6, 7, 8',
        (project,),
    )


class PlanSession:
    """Runs each statement for real and keeps the plan of every one: the same text and values the
    repository sent, so the plan is the plan of the statement a request runs."""

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        # A request's session is always inside its transaction (SQLAlchemy 2.0 autobegin), which
        # SAVEPOINT and SET LOCAL need; the test's autocommit connection opens one the same way.
        conn.execute('BEGIN')
        self._conn = conn
        self.plans: list[str] = []

    def begin_nested(self) -> Any:
        conn = self._conn

        class _Savepoint:
            async def __aenter__(self) -> None:
                conn.execute('SAVEPOINT plan_count')

            async def __aexit__(self, kind: Any, exc: Any, tb: Any) -> bool:
                conn.execute(
                    'RELEASE SAVEPOINT plan_count'
                    if exc is None
                    else 'ROLLBACK TO SAVEPOINT plan_count'
                )
                return False

        return _Savepoint()

    async def execute(self, statement: Any, params: Any = None) -> Any:
        # here, not at the top: the module is also imported as ``db._item_read_support`` from outside
        # tests/db, where the sibling ``_site_plan`` is not on the path
        from _site_plan import explain
        from sqlalchemy.dialects import postgresql

        compiled = statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={'render_postcompile': True}
        )
        sql, values = str(compiled), {**compiled.params, **(params or {})}
        if not sql.startswith(('SET LOCAL', 'EXPLAIN')):
            self.plans.append(explain(self._conn, sql, values, bodies=False))
        try:
            cursor = self._conn.execute(sql, values)
        except psycopg.errors.QueryCanceled as exc:
            # as the engine reports it: a budgeted count answers "not counted" on this error
            raise DBAPIError(sql, values, exc) from exc
        return _Rows(cursor)


class _Rows:
    def __init__(self, cursor: psycopg.Cursor[Any]) -> None:
        names = [c.name for c in cursor.description or []]
        # the raw rows too: columns that share a name (four unnamed counts) collapse in a dict
        self.tuples = cursor.fetchall() if names else []
        self._rows = [dict(zip(names, r, strict=True)) for r in self.tuples]

    def __iter__(self) -> Any:
        from types import SimpleNamespace

        return iter([SimpleNamespace(_mapping=r, **r) for r in self._rows])

    def all(self) -> list[Any]:
        return list(self)

    def first(self) -> Any:
        rows = list(self)
        return rows[0] if rows else None

    def one(self) -> Any:
        rows = list(self)
        assert len(rows) == 1, f'one row expected, got {len(rows)}'
        return rows[0]

    def one_or_none(self) -> Any:
        rows = list(self)
        assert len(rows) <= 1, f'one row at most expected, got {len(rows)}'
        return rows[0] if rows else None

    def scalar_one_or_none(self) -> Any:
        return next(iter(self._rows[0].values())) if self._rows else None

    def scalar_one(self) -> Any:
        return next(iter(self._rows[0].values()))
