"""What the isolation sweep reads from PostgreSQL to prove a route stayed inside its project.

Every table that row-level security protects is found from the catalogue (``pg_class``), never
from a list kept here, so a table a later migration adds is covered at once. Rows are read as the
application role under one project's scope (``op.scope`` and ``op.project_id``, set the way
``src/db/session.py`` sets them), so a project's rows are exactly what the policies let it see.

Three questions, each answered from the database and not from what a route says about itself:

* :func:`snapshot` - the count and an md5 of the ordered rows of every table, for one project:
  equal before and after a route means the route changed none of them;
* :func:`foreign_rows_seen` - under one project's scope, how many rows of another project does a
  table show (row-level security: none);
* :func:`visible_ids` - every public id (uuid, or 32 lowercase hex) in one project's rows, so a
  response can be scanned for another project's ids.
"""

from __future__ import annotations

import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import psycopg
from psycopg import sql


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

#: A project's columns that name a project; a table with one of them is a "direct" table, a table
#: with none is a child that reaches its project through a parent row.
PROJECT_COLUMNS = ('project_id', 'target_project_id')
#: Tables whose policy also shows a row to a project that does not own it (a shared model, its
#: share rows and its engines are read by the consumers, ``src/db/migrations/schema_0001/security.py``),
#: and the expression that names the owner. A project's rows are the ones it owns.
SHARED_READ_OWNER = {
    'model_shares': 'op_model_project(t.model_id)',
    'model_engines': 'op_model_project(t.model_id)',
}

_UUID = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
_HEX32 = r'\m[0-9a-f]{32}\M'
_ID_TOKEN = re.compile(rf'{_UUID}|(?<![0-9a-f])[0-9a-f]{{32}}(?![0-9a-f])')
_SCOPE = "SELECT set_config('op.scope', 'project', true), set_config('op.project_id', %s, true)"

_TABLES = """
    SELECT n.nspname, c.relname,
           (SELECT a.attname FROM pg_attribute a
             WHERE a.attrelid = c.oid AND a.attname = ANY(%s) AND NOT a.attisdropped
             ORDER BY a.attnum LIMIT 1)
      FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
     WHERE c.relkind IN ('r', 'p') AND c.relrowsecurity AND c.relforcerowsecurity
       AND n.nspname NOT IN ('pg_catalog', 'information_schema')
       AND NOT c.relispartition
     ORDER BY n.nspname, c.relname
"""


@dataclass(frozen=True)
class ScopedTable:
    """One table row-level security protects, and the column that names its project (``None``
    for a child table that reaches the project through a parent)."""

    schema: str
    name: str
    project_column: str | None

    @property
    def owner(self) -> sql.Composable | None:
        """The expression naming the project that owns a row (``None``: a child table, whose rows
        are visible only through an owned parent)."""
        if self.project_column is not None:
            return sql.SQL('t.{}').format(sql.Identifier(self.project_column))
        if self.name in SHARED_READ_OWNER:
            return sql.SQL(SHARED_READ_OWNER[self.name])
        return None

    def owned_by(self, project: uuid.UUID) -> sql.Composable:
        """A WHERE clause keeping the rows ``project`` owns (all that its scope shows, for a child)."""
        owner = self.owner
        if owner is None:
            return sql.SQL('true')
        return sql.SQL('{} = {}').format(owner, sql.Literal(project))

    @property
    def ident(self) -> sql.Identifier:
        return sql.Identifier(self.schema, self.name)

    @property
    def label(self) -> str:
        return f'{self.schema}.{self.name}'


def scoped_tables(conninfo: str) -> tuple[ScopedTable, ...]:
    """Every project-scoped table, read from the catalogue (``conninfo``: the superuser's)."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        rows = conn.execute(_TABLES, (list(PROJECT_COLUMNS),)).fetchall()
    return tuple(ScopedTable(schema, name, column) for schema, name, column in rows)


@contextmanager
def _session(where: str | psycopg.Connection) -> Iterator[psycopg.Connection]:
    """A transaction on ``where``: a connection the caller keeps, or a conninfo to open one for this read."""
    if isinstance(where, str):
        with psycopg.connect(where) as conn:
            yield conn
        return
    with where.transaction():
        yield where


def _scoped(conn: psycopg.Connection, project: uuid.UUID) -> None:
    conn.execute(_SCOPE, (str(project),))


def snapshot(
    where: str | psycopg.Connection, tables: Sequence[ScopedTable], project: uuid.UUID
) -> dict[str, tuple[int, str]]:
    """Per table, the count of the rows ``project`` owns and an md5 of them in text order
    (``where``: the application role's, read under the project's scope)."""
    parts = [
        sql.SQL(
            'SELECT {label}, count(*), '
            "md5(coalesce(string_agg(t::text, E'\\n' ORDER BY t::text), '')) FROM {table} t "
            'WHERE {owned}'
        ).format(label=sql.Literal(table.label), table=table.ident, owned=table.owned_by(project))
        for table in tables
    ]
    with _session(where) as conn:
        _scoped(conn, project)
        rows = conn.execute(sql.SQL(' UNION ALL ').join(parts)).fetchall()
    return {label: (count, digest) for label, count, digest in rows}


def changed_tables(
    before: dict[str, tuple[int, str]], after: dict[str, tuple[int, str]]
) -> list[str]:
    """The tables whose rows differ between two snapshots."""
    return sorted(label for label in before if before[label] != after.get(label))


def foreign_rows_seen(
    conninfo: str,
    super_conninfo: str,
    tables: Sequence[ScopedTable],
    asker: uuid.UUID,
    other: uuid.UUID,
) -> dict[str, tuple[int, int]]:
    """Per table, ``(rows of other the superuser holds, rows of other the asker's scope shows)``.

    A direct table is asked for the rows that name ``other``; a child table has no such column,
    so the rows the asker sees are matched, by md5, against the rows ``other``'s own scope sees.
    The second number is what row-level security must make 0."""
    out: dict[str, tuple[int, int]] = {}
    with psycopg.connect(conninfo) as conn, psycopg.connect(super_conninfo, autocommit=True) as sup:
        _scoped(conn, other)
        theirs = {t.label: _row_digests(conn, t) for t in tables if t.project_column is None}
        conn.rollback()
        _scoped(conn, asker)
        for table in tables:
            if table.project_column is None:
                mine = _row_digests(conn, table)
                out[table.label] = (len(theirs[table.label]), len(mine & theirs[table.label]))
                continue
            counts = sql.SQL('SELECT count(*) FROM {} WHERE {} = %s').format(
                table.ident, sql.Identifier(table.project_column)
            )
            seen = conn.execute(counts, (other,)).fetchone()
            held = sup.execute(counts, (other,)).fetchone()
            out[table.label] = (held[0] if held else 0, seen[0] if seen else 0)
    return out


def _row_digests(conn: psycopg.Connection, table: ScopedTable) -> set[str]:
    query = sql.SQL('SELECT md5(t::text) FROM {} t').format(table.ident)
    return {row[0] for row in conn.execute(query)}


_ID_SQL = sql.SQL(
    'SELECT DISTINCT op_hit[1] FROM {table} t, '
    "regexp_matches(to_jsonb(t)::text, '(' || %s || ')', 'g') AS op_hit WHERE {owned}"
)


def visible_ids(
    where: str | psycopg.Connection,
    tables: Sequence[ScopedTable],
    project: uuid.UUID,
    *,
    owned: bool,
) -> frozenset[str]:
    """Every public id (a uuid, or 32 lowercase hex) in ``project``'s rows, plus the project's own
    id; each uuid is also kept in its undashed wire form. ``owned`` keeps the rows the project owns;
    otherwise every row its scope shows (a model another project shared with it included)."""
    pattern = f'{_UUID}|{_HEX32}'
    found: set[str] = {str(project)}
    with _session(where) as conn:
        _scoped(conn, project)
        for table in tables:
            query = _ID_SQL.format(
                table=table.ident, owned=table.owned_by(project) if owned else sql.SQL('true')
            )
            found.update(r[0] for r in conn.execute(query, (pattern,)))
    return frozenset(found | {i.replace('-', '') for i in found})


def ids_in(text: str) -> set[str]:
    """Every uuid or 32-hex token in ``text`` (a response body), lowercased."""
    return set(_ID_TOKEN.findall(text.lower()))


def foreign_ids(
    where: str | psycopg.Connection,
    tables: Sequence[ScopedTable],
    asker: uuid.UUID,
    others: Iterable[uuid.UUID],
) -> frozenset[str]:
    """The public ids of the rows ``others`` own that ``asker`` cannot see itself (an id the asker
    may read, such as a model shared with it, is not a leak when the asker serves it)."""
    mine = visible_ids(where, tables, asker, owned=False)
    out: set[str] = set()
    for other in others:
        out |= visible_ids(where, tables, other, owned=True)
    return frozenset(out - mine)
