"""Revision 0053_autovacuum_tuning rendered to SQL with no database: per-table autovacuum and analyze parameters.

That the server really holds them (``pg_class.reloptions``) is ``tests/db/test_autovacuum_tuning.py`` (pending
the wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache

from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.base import Base
from src.db.migrations.schema_0053 import changes
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0053_autovacuum_tuning'
TABLES = (
    'photo_state',
    'membership_state',
    'face_state',
    'faces',
    'event_details',
    'entity_state',
    'entity_edges',
    'entity_relations',
)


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


def test_the_revision_follows_the_ui_preferences_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0053_autovacuum_tuning'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0052_ui_preferences'
    # 0054_vchord_indexes follows it (0070_transcript_link_key is the head)
    assert code_head() == HEAD
    assert (
        ScriptDirectory.from_config(migrate.alembic_config())
        .get_revision('0054_vchord_indexes')
        .down_revision
        == module.revision
    )


def test_every_hot_table_exists_and_gets_both_scale_factors_below_the_server_default() -> None:
    importlib.import_module('src.db.models')
    assert tuple(changes.TUNING) == TABLES
    for table in TABLES:
        assert table in Base.metadata.tables
        params = changes.TUNING[table]
        assert set(params) == {
            'autovacuum_vacuum_scale_factor',
            'autovacuum_analyze_scale_factor',
        }
        assert 0 < params['autovacuum_vacuum_scale_factor'] < 0.2  # PostgreSQL default 0.2
        assert 0 < params['autovacuum_analyze_scale_factor'] < 0.1  # PostgreSQL default 0.1


def test_the_upgrade_sets_the_parameters_on_each_table() -> None:
    statements = re.findall(r'^ALTER TABLE (\w+) SET \(([^)]*)\)', upgrade_sql(), flags=re.M)
    assert [t for t, _ in statements] == list(TABLES)
    for table, body in statements:
        found = dict(re.findall(r'(autovacuum_\w+) = ([0-9.]+)', body))
        assert {k: float(v) for k, v in found.items()} == changes.TUNING[table]


def test_the_downgrade_resets_the_same_parameters_and_nothing_is_granted() -> None:
    statements = re.findall(r'^ALTER TABLE (\w+) RESET \(([^)]*)\)', downgrade_sql(), flags=re.M)
    assert [t for t, _ in statements] == list(TABLES)
    for table, body in statements:
        assert [p.strip() for p in body.split(',')] == list(changes.TUNING[table])
    assert 'GRANT' not in upgrade_sql().upper()
