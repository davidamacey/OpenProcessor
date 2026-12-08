"""What a test must do after it writes ``project_settings`` or ``users`` with raw SQL.

The application bumps a ``deployment_counters`` row in the same transaction as such a write
(``src/db/repos/deployment_counters.py``), and a process re-reads the counters at most once a second. A test
that writes with its own SQL bumps the row and expires the process snapshot, as the repository functions and
the commit hook do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg

from src.db.repos import deployment_counters as counters
from src.services.projects import counter_watch
from src.services.projects.counter_watch import get_counter_watch


if TYPE_CHECKING:
    import uuid

_BUMP = (
    'INSERT INTO deployment_counters (name, value) VALUES (%s, 1) '
    'ON CONFLICT (name) DO UPDATE SET value = deployment_counters.value + 1'
)


def _bump(pg: Any, name: str) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(_BUMP, (name,))
    get_counter_watch().expire()


def install_watch(watch: counter_watch.CounterWatch | None) -> None:
    """Make ``watch`` the process watch (``None``: build a fresh one on first use)."""
    counter_watch._PROCESS.clear()
    if watch is not None:
        counter_watch._PROCESS['watch'] = watch


def settings_written(pg: Any, project: uuid.UUID) -> None:
    _bump(pg, counters.settings_counter(project))


def accounts_written(pg: Any) -> None:
    _bump(pg, counters.ACCOUNTS_COUNTER)
