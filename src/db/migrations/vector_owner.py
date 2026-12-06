"""An autocommit connection as ``op_vector``, the owner of the ``vec`` tables, for a revision that changes them.

The owner role may not index or alter a ``vec`` table (``op_vector`` owns them, ``src/db/vector_ddl.py``), so a
revision that builds an index on one opens this connection with the runner's own settings (``scripts/db/migrate.py``
passes them in ``config.attributes['settings']``). It is outside any transaction: ``CREATE INDEX CONCURRENTLY``
cannot run inside one (PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"), and an open revision
transaction would make the build wait for it forever, so the caller holds an Alembic ``autocommit_block`` too.
``lock_timeout`` bounds each wait, so a stuck upgrade fails and can be re-run.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from alembic import op
from sqlalchemy import create_engine, pool, text

from src.config.database import CONNECT_TIMEOUT_S
from src.db.engine import database_url


if TYPE_CHECKING:
    from collections.abc import Iterator

    from sqlalchemy.engine import Connection

    from src.config.database import DatabaseSettings


@contextmanager
def vector_owner_connection(revision: str, lock_timeout: str) -> Iterator[Connection]:
    """The connection, named ``op-migrate-<revision>``; refuses a run without the runner's settings."""
    settings: DatabaseSettings | None = op.get_context().config.attributes.get('settings')  # type: ignore[union-attr]
    if settings is None:
        msg = (
            f'revision {revision} changes the vector tables as op_vector: run it through scripts/db/migrate.py, '
            'which passes its settings in config.attributes["settings"]'
        )
        raise RuntimeError(msg)
    url = database_url(settings, 'vector', direct=True, application_name=f'op-migrate-{revision}')
    engine = create_engine(
        url,
        connect_args={'connect_timeout': CONNECT_TIMEOUT_S},
        hide_parameters=True,
        poolclass=pool.NullPool,
    )
    try:
        with engine.connect() as raw:
            conn = raw.execution_options(isolation_level='AUTOCOMMIT')
            conn.execute(text(f"SET lock_timeout = '{lock_timeout}'"))
            yield conn
    finally:
        engine.dispose()
