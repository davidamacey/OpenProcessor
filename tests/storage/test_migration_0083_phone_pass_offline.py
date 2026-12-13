"""Revision 0083_phone_pass_progress with no database: the chain, the four columns and their two checks, the
downgrade, and the models they must match.

The expectations are written out here from the lane's plan (the live backup pass of a phone device row), never read from the
revision. What needs a server (the SQL running, the models equal to the migrated schema) is
``tests/db/test_migrations.py`` and ``tests/db/test_schema_matches_plan.py``, pending the wave.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

from _phone_pass_plan import ADDED_COLUMNS, NAMED_CHECKS
from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0083_phone_pass_progress'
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


def test_the_revision_chains_on_0082_and_is_followed_by_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0083_phone_pass_progress'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0082_privacy_and_video_reads'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    # 0084 and later chain on it: the head of the code reaches 0083 through the later down_revisions
    assert code_head() == HEAD != module.revision
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_four_columns_are_added_with_constant_defaults_so_no_row_is_rewritten() -> None:
    sql = upgrade_sql()
    for column in (
        'in_flight integer NOT NULL DEFAULT 0',
        'pass_total integer NOT NULL DEFAULT 0',
        "pass_state text NOT NULL DEFAULT 'idle'",
        'pass_started_at timestamptz NULL',
    ):
        assert f'ALTER TABLE phone_devices ADD COLUMN IF NOT EXISTS {column}' in sql, column
    assert sql.index("SET LOCAL lock_timeout = '60s'") < sql.index('ADD COLUMN')


def test_the_state_is_a_closed_list_and_in_flight_never_exceeds_the_total() -> None:
    sql = upgrade_sql()
    assert (
        "ADD CONSTRAINT ck_phone_devices_pass_state CHECK (pass_state IN ('idle', 'running', 'deferred')) NOT VALID"
        in sql
    )
    assert (
        'ADD CONSTRAINT ck_phone_devices_pass_counts CHECK (in_flight >= 0 AND in_flight <= pass_total) NOT VALID'
        in sql
    )
    for name in ('pass_state', 'pass_counts'):
        assert f'VALIDATE CONSTRAINT ck_phone_devices_{name}' in sql
        assert f'DROP CONSTRAINT IF EXISTS ck_phone_devices_{name}' in sql, (
            'a replay drops it first'
        )


def test_the_downgrade_drops_the_checks_and_then_the_columns() -> None:
    sql = downgrade_sql()
    last_check = sql.rindex('DROP CONSTRAINT IF EXISTS')
    first_column = sql.index('DROP COLUMN IF EXISTS')
    assert last_check < first_column
    for column in ('in_flight', 'pass_total', 'pass_state', 'pass_started_at'):
        assert f'ALTER TABLE phone_devices DROP COLUMN IF EXISTS {column}' in sql


def test_the_model_has_the_same_columns_and_checks() -> None:
    table = Base.metadata.tables['phone_devices']
    assert [c.name for c in table.columns][-4:] == list(ADDED_COLUMNS['phone_devices'])
    assert table.c.pass_started_at.nullable
    assert table.c.in_flight.server_default is not None
    names = {c.name for c in table.constraints}
    assert names >= NAMED_CHECKS
