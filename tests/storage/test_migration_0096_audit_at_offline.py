"""Revision 0096_audit_at_covers_subject with no database: the time index of the audit log is rebuilt without blocking
writes and carries the column the read policy tests, the downgrade builds the index of 0036 back, and the model matches.

The expectations are written out here, never read from the revision. What needs a server (the SQL running, the plan of
the capped count as the application role) is ``tests/db/test_migrations.py`` and ``tests/db/test_accounts_plans.py``,
pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0096_audit_at_covers_subject'
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def test_the_revision_chains_on_0095_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0096_audit_at_covers_subject' != HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0095_plate_search_reads'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_index_is_rebuilt_without_blocking_writes_and_covers_the_policy_column() -> None:
    up = upgrade_sql()
    drop = 'DROP INDEX CONCURRENTLY IF EXISTS ix_audit_events_at'
    create = (
        'CREATE INDEX CONCURRENTLY ix_audit_events_at ON audit_events (at DESC, event_key DESC) '
        'INCLUDE (subject_user_key)'
    )
    assert drop in up
    assert create in up
    assert up.index(drop) < up.index(create)
    assert "SET lock_timeout = '60s'" in up


def test_the_downgrade_builds_the_index_of_0036_back() -> None:
    down = downgrade_sql()
    assert (
        'CREATE INDEX CONCURRENTLY ix_audit_events_at ON audit_events (at DESC, event_key DESC)'
        in down
    )
    assert 'INCLUDE' not in down


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0096') / 'changes.py').read_text()
    assert 'src.db.models' not in text
    assert 'src.domain' not in text, 'a released revision keeps what it did: names are written out'


def test_the_model_index_includes_the_policy_column() -> None:
    table = Base.metadata.tables['audit_events']
    index = next(i for i in table.indexes if i.name == 'ix_audit_events_at')
    assert [str(e) for e in index.expressions] == ['at DESC', 'event_key DESC']
    assert index.dialect_options['postgresql']['include'] == ['subject_user_key']
