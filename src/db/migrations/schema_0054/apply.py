"""The steps of revision 0054 in the order they run, up and down (the revision file only calls them).

1. As the owner, in the revision's transaction: every space's ``vector_index`` spec becomes the vchordrq spec
   sized from its table's row estimate (``pg_class.reltuples``, kept by VACUUM, ANALYZE and CREATE INDEX; the
   owner cannot read the rows of a ``vec`` table and the estimate is all the lists rule needs).
2. Outside any transaction (``autocommit_block``: an open transaction would make ``CREATE INDEX CONCURRENTLY``
   wait for it forever), as ``op_vector``, which owns the ``vec`` tables (the owner role may not build an index
   on them): for every table that has an HNSW index, the vchordrq index is built concurrently under the staging
   name, checked valid, the HNSW index dropped concurrently and the staging index renamed into its place. Reads
   and writes go on throughout (the HNSW index serves until the drop); ``lock_timeout`` bounds each wait so a
   stuck upgrade fails and can be re-run (every step is idempotent: a leftover staging index is dropped first).

The way down is the same swap the other way round (an HNSW index built concurrently, the vchordrq one dropped)
and the specs written back to revision 0014's body.

The run-mode check of ``embedding_reindex_runs`` gains ``relist`` (a run that rebuilds only a ready space's
index for its current rows); the way down deletes the relist runs (history only) and restores the check.

A table with no HNSW index (a space still filling, or failed) gets only its spec: its build job makes the
vchordrq index when the fill ends.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from alembic import op
from sqlalchemy import create_engine, pool, text

from src.config.database import CONNECT_TIMEOUT_S
from src.db.engine import database_url
from src.db.migrations.schema_0054 import changes


if TYPE_CHECKING:
    from collections.abc import Iterator

    from sqlalchemy.engine import Connection

    from src.config.database import DatabaseSettings


def _spaces() -> list[Any]:
    return list(op.get_bind().execute(text(changes.SPACES_SQL)).all())


def _exists(conn: Connection, table: str, prefix: str) -> bool:
    name = f'{changes.SCHEMA}.{changes.index_name(table, prefix)}'
    return bool(conn.execute(text(changes.INDEX_EXISTS_SQL), {'name': name}).scalar_one())


def _require_valid(conn: Connection, table: str, prefix: str) -> None:
    name = f'{changes.SCHEMA}.{changes.index_name(table, prefix)}'
    if not conn.execute(text(changes.INDEX_VALID_SQL), {'name': name}).scalar_one_or_none():
        msg = f'the index {name} was not built valid; re-run the upgrade'
        raise RuntimeError(msg)


@contextmanager
def _vector_connection() -> Iterator[Connection]:
    """An autocommit connection as ``op_vector`` with the runner's own settings (``scripts/db/migrate.py``
    passes them in ``config.attributes['settings']``); the tables' owner is the only role that may index
    them."""
    settings: DatabaseSettings | None = op.get_context().config.attributes.get('settings')  # type: ignore[union-attr]
    if settings is None:
        msg = (
            'revision 0054 swaps vector indexes as op_vector: run it through scripts/db/migrate.py, '
            'which passes its settings in config.attributes["settings"]'
        )
        raise RuntimeError(msg)
    url = database_url(settings, 'vector', direct=True, application_name='op-migrate-0054')
    engine = create_engine(
        url,
        connect_args={'connect_timeout': CONNECT_TIMEOUT_S},
        hide_parameters=True,
        poolclass=pool.NullPool,
    )
    try:
        with engine.connect() as raw:
            conn = raw.execution_options(isolation_level='AUTOCOMMIT')
            conn.execute(text(f"SET lock_timeout = '{changes.LOCK_TIMEOUT}'"))
            yield conn
    finally:
        engine.dispose()


def _swap(rows: list[Any], *, up: bool) -> None:
    """The index swap of every table that holds the old kind of index (read as the owner: the catalogue
    is public), as ``op_vector`` and outside a transaction; nothing to swap opens no connection."""
    old = 'hv' if up else 'rq'
    owner = op.get_bind()
    todo = [row for row in rows if _exists(owner, row.vector_table, old)]
    if not todo:
        return
    with op.get_context().autocommit_block(), _vector_connection() as conn:
        for row in todo:
            table = row.vector_table
            if up:
                conn.execute(text(changes.drop(table, 'rs')))
                conn.execute(
                    text(changes.create_vchordrq(table, changes.vchord_spec(row.rows, row.dim)))
                )
                _require_valid(conn, table, 'rs')
                conn.execute(text(changes.drop(table, 'hv')))
                conn.execute(text(changes.rename_staging(table)))
            else:
                conn.execute(text(changes.drop(table, 'hv')))
                conn.execute(text(changes.create_hnsw(table)))
                _require_valid(conn, table, 'hv')
                conn.execute(text(changes.drop(table, 'rq')))


def upgrade_all() -> None:
    for statement in changes.mode_check(changes.MODES_UP):
        op.execute(statement)
    rows = _spaces()
    for row in rows:
        spec = changes.vchord_spec(row.rows, row.dim)
        op.execute(text(changes.SET_SPEC_SQL).bindparams(spec=changes.spec_json(spec), id=row.id))
    _swap(rows, up=True)


def downgrade_all() -> None:
    rows = _spaces()
    _swap(rows, up=False)
    for row in rows:
        op.execute(
            text(changes.SET_SPEC_SQL).bindparams(
                spec=changes.spec_json(changes.HNSW_SPEC), id=row.id
            )
        )
    op.execute(changes.DROP_RELIST_RUNS_SQL)
    for statement in changes.mode_check(changes.MODES_DOWN):
        op.execute(statement)
