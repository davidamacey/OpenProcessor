"""Revision 0097_live_keys_active_jobs with no database: two partial indexes built without blocking writes, the
downgrade drops both, and the models match.

The expectations are written out here, never read from the revision. What needs a server (the SQL running, the plans of
``accounts.revoke_user_keys`` and ``bakeoff.active_bakeoffs`` as the application role) is ``tests/db/test_migrations.py``,
``tests/db/test_accounts_site_plans.py`` and ``tests/db/test_bakeoff_site_plans.py``, pending the wave run.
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


MODULE = 'src.db.migrations.versions.0097_live_keys_active_jobs'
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


def test_the_revision_chains_on_0096_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0097_live_keys_active_jobs'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0096_audit_at_covers_subject'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD != module.revision


def test_both_indexes_are_built_without_blocking_writes() -> None:
    up = upgrade_sql()
    keys = (
        'CREATE INDEX CONCURRENTLY ix_api_keys_user_live ON api_keys (user_key) '
        'WHERE revoked_at IS NULL'
    )
    jobs = (
        'CREATE INDEX CONCURRENTLY ix_jobs_active ON jobs (kind) '
        "WHERE status IN ('cancelling', 'paused', 'queued', 'running')"
    )
    assert keys in up
    assert jobs in up
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_api_keys_user_live' in up
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_jobs_active' in up
    assert "SET lock_timeout = '60s'" in up


def test_the_downgrade_drops_both_indexes() -> None:
    down = downgrade_sql()
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_jobs_active' in down
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_api_keys_user_live' in down
    assert 'CREATE' not in down


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0097') / 'changes.py').read_text()
    assert 'src.db.models' not in text
    assert 'src.domain' not in text, 'a released revision keeps what it did: names are written out'


def test_the_models_hold_both_partial_indexes() -> None:
    keys = next(
        i for i in Base.metadata.tables['api_keys'].indexes if i.name == 'ix_api_keys_user_live'
    )
    assert [c.name for c in keys.columns] == ['user_key']
    assert str(keys.dialect_options['postgresql']['where']) == 'revoked_at IS NULL'
    jobs = next(i for i in Base.metadata.tables['jobs'].indexes if i.name == 'ix_jobs_active')
    assert [c.name for c in jobs.columns] == ['kind']
    assert (
        str(jobs.dialect_options['postgresql']['where'])
        == "status IN ('cancelling', 'paused', 'queued', 'running')"
    )
