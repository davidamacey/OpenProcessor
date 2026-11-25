"""The canary of text on an object (pending the wave run; needs PostgreSQL 18).

A marker is planted as a reading in a library in ``raw``: a worker's reading, a drawn box with text, a
typed reading and a whole-photo line on a box. Before the purge the marker is in exactly the sinks
``INTERFACE.md`` section 4 names as storing text (S1 to S5): every other text-bearing column of every
table holds none, so no sink that "never holds text" does. After the purge, with the mode ``off``, a scan
of every text, JSON, text-array and text-search column of the schemas ``public`` and ``txt`` finds the
marker nowhere, and no log line of the run holds it (the redaction of ``src.core.logging`` is in place).
Synthetic marker only.
"""

from __future__ import annotations

import asyncio
import io
import logging
import uuid
from typing import Any

import psycopg
import pytest
import structlog
from _identity_text_world import READ, STEM, holders, marked_profile, planted
from psycopg import sql

from src.core import logging as app_logging
from src.db.repos.erasure import set_guard
from src.db.session import async_session_factory, project_tx
from src.services.curation import identity_text_purge as purge


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]
__all__ = ['marked_profile', 'planted']

SCHEMAS = ('public', 'txt')
TEXT_COLUMNS = (
    "(c.data_type IN ('text', 'character varying', 'jsonb', 'json', 'tsvector') "
    "OR c.udt_name = '_text')"
)
STORING = {
    'public.box_texts',
    'public.box_state',
    'public.claims',
    'public.text_lines',
    'public.photo_search',
    'txt.item_box_text',
}
"""The sinks S1 to S5 of the table in ``INTERFACE.md`` section 4: where text on an object may be."""


def tables_holding(conn: Any) -> set[str]:
    """Every base table of the schemas with a text-bearing column that holds the marker, by a scan of
    each such column (the superuser sees every row)."""
    columns: dict[str, list[str]] = {}
    listing = (
        'SELECT c.table_schema, c.table_name, c.column_name FROM information_schema.columns c '
        'JOIN information_schema.tables t ON t.table_schema = c.table_schema '
        "AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE' "
        f'WHERE c.table_schema = ANY(%s) AND {TEXT_COLUMNS}'  # nosec B608
    )
    for schema, table, column in conn.execute(listing, (list(SCHEMAS),)):
        columns.setdefault(f'{schema}.{table}', []).append(column)
    found: set[str] = set()
    for qualified, names in columns.items():
        schema, table = qualified.split('.')
        test = sql.SQL(' OR ').join(
            sql.SQL('upper({}::text) LIKE {}').format(sql.Identifier(n), sql.Placeholder())
            for n in names
        )
        query = sql.SQL('SELECT 1 FROM {} WHERE {} LIMIT 1').format(
            sql.Identifier(schema, table), test
        )
        if conn.execute(query, [f'%{STEM}%'] * len(names)).fetchone() is not None:
            found.add(qualified)
    return found


@pytest.fixture
def rendered() -> Any:
    """The text the application's own formatter renders, as ``tests/core/test_logging_redaction.py``
    taps it: ``configure_logging`` is run and a second handler with its formatter writes to a buffer."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    structlog.reset_defaults()
    app_logging.configure_logging(json_logs=True, log_level='INFO')
    buffer = io.StringIO()
    tap = logging.StreamHandler(buffer)
    tap.setFormatter(root.handlers[0].formatter)
    root.addHandler(tap)
    yield buffer
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.reset_defaults()


async def run_chunk(project: uuid.UUID, photo_key: int, row: uuid.UUID) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await set_guard(session, row)
        await purge.purge_chunk(session, project, [photo_key], ())


def test_before_the_purge_the_marker_is_in_the_storing_sinks_and_nowhere_else(
    planted: Any, pg_env: Any
) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        found = tables_holding(conn)
    assert found == STORING, f'a sink the table does not name holds text: {sorted(found - STORING)}'


def test_after_the_purge_no_table_and_no_log_line_holds_the_marker(
    planted: Any, pg_env: Any, rendered: io.StringIO
) -> None:
    project, photo_key, row = planted
    asyncio.run(run_chunk(project, photo_key, row))
    # a careless call that names a reading: the redaction must mask it in the rendered line
    structlog.get_logger('canary').info('purged', text=READ, box={'text_raw': READ})
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        assert tables_holding(conn) == set()
    assert set(asyncio.run(holders(project)).values()) == {0}
    out = rendered.getvalue()
    assert out.strip(), 'nothing was rendered: the log check proved nothing'
    assert STEM not in out
