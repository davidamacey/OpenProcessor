"""Revision 0049_library_scan_queue rendered to SQL with no database: the queue check gains ``library_scan``.

What only a server can answer (that the swap runs on a fresh and an installed database) is in the whole-schema
comparisons of ``tests/db`` (pending the wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache

from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.config.queue import QUEUE_PROFILE, TaskQueues
from src.db.migrations.schema_0037.changes import QUEUE_NAMES_0037
from src.db.migrations.schema_0049 import changes
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0049_library_scan_queue'
CHECK = 'ck_queue_controls_queue'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def _list(sql: str, constraint: str) -> tuple[str, ...]:
    found = re.search(rf'ADD CONSTRAINT {constraint} CHECK \(queue IN \(([^)]*)\)\)', sql)
    assert found, sql
    return tuple(re.findall(r"'([a-z_]+)'", found.group(1)))


def test_the_revision_follows_the_phone_features_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0049_library_scan_queue'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0048_phone_features'
    assert code_head() == HEAD


def test_the_queue_list_gains_library_scan_and_nothing_else() -> None:
    assert (*QUEUE_NAMES_0037, 'library_scan') == changes.QUEUE_NAMES_0049
    assert _list(upgrade_sql(), CHECK) == changes.QUEUE_NAMES_0049
    assert re.findall(r'^ALTER TABLE (\w+)', upgrade_sql(), flags=re.M) == ['queue_controls'] * 2


def test_the_list_is_what_the_build_declares_and_the_queue_runs_with_the_core_services() -> None:
    assert TaskQueues.ALL[: len(changes.QUEUE_NAMES_0049)] == changes.QUEUE_NAMES_0049
    assert TaskQueues.LIBRARY_SCAN == 'library_scan'
    assert QUEUE_PROFILE[TaskQueues.LIBRARY_SCAN] == 'core'


def test_the_downgrade_deletes_a_hold_on_the_queue_then_restores_the_old_list_valid() -> None:
    sql = downgrade_sql()
    assert sql.index("DELETE FROM queue_controls WHERE queue = 'library_scan'") < sql.index(
        'DROP CONSTRAINT ' + CHECK
    )
    assert _list(sql, CHECK) == QUEUE_NAMES_0037
    assert 'NOT VALID' not in sql
