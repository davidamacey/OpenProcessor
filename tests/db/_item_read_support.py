"""A small project of items for the object-list plan tests, and the hook for the gate's big one.

If ``OP_CH2_SEED_PROJECT`` names a project, the tests read that project's tables as they are (no
set-up, no clean-up, planner settings untouched). Otherwise they build :data:`ROWS` items of their
own and set ``enable_seqscan = off`` so a plan that could use an index must (the pattern of
``test_events_cursor.py``).
"""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Sequence

    import psycopg


ROWS = 3000
CLASSES = 5


def seeded_project() -> uuid.UUID | None:
    raw = os.environ.get('OP_CH2_SEED_PROJECT')
    return uuid.UUID(raw) if raw else None


def new_project(conn: psycopg.Connection[Any]) -> uuid.UUID:
    project, slug = uuid.uuid4(), f'rd-{uuid.uuid4().hex[:8]}'
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, index_prefix, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, %s, 'test')",
        (project, slug, slug, f'{slug}__', f'projects/{slug}', f'{slug}__', slug),
    )
    return project


def seed_items(conn: psycopg.Connection[Any], project: uuid.UUID, rows: int = ROWS) -> None:
    """``rows`` photos with one item each: five classes, half validated, a seventh without a
    confidence, distinct update times."""
    seed_photos(conn, [project], rows)
    seed_item_rows(conn, project)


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


def seed_item_rows(conn: psycopg.Connection[Any], project: uuid.UUID) -> None:
    """One item, with its state and the summary, for each photo the project already has."""
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) '
        'SELECT project_id, photo_key, gen_random_uuid() FROM photos WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, class_id, class_validated, class_confidence, '
        'region_revision, created_at, updated_at) '
        "SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, '{0,0,1,1}', random(), 1, "
        "'detector', 0, (i.item_key %% %s)::int, i.item_key %% 2 = 0, "
        'CASE WHEN i.item_key %% 7 = 0 THEN NULL ELSE random() END, 0, '
        "now() - (i.item_key || ' seconds')::interval, now() - (i.item_key || ' seconds')::interval "
        'FROM items i WHERE i.project_id = %s',
        (CLASSES, project),
    )
    fill_item_summary(conn, project)
    conn.execute('ANALYZE item_state')
    conn.execute('ANALYZE items')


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
        from sqlalchemy.dialects import postgresql

        compiled = statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={'render_postcompile': True}
        )
        sql, values = str(compiled), {**compiled.params, **(params or {})}
        if not sql.startswith(('SET LOCAL', 'EXPLAIN')):
            self.plans.append('\n'.join(r[0] for r in self._conn.execute('EXPLAIN ' + sql, values)))
        cursor = self._conn.execute(sql, values)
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

    def scalar_one(self) -> Any:
        return next(iter(self._rows[0].values()))
