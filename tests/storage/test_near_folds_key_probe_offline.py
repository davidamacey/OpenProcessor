"""Revision 0065_near_folds_key_probe rendered to SQL with no database (lane c-p18reds): the two-edit probe reads
its deletion-key index one key at a time, and the downgrade puts the body of 0058 back (offline)."""

from __future__ import annotations

import importlib
import io

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.migrations.schema_0011 import txt_search


MODULE = 'src.db.migrations.versions.0065_near_folds_key_probe'
OVERLAP = 't.del_keys && v_keys'
PROBE = 't.del_keys @> ARRAY[k.del_key]'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_chain_floor() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0065_near_folds_key_probe'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0063_phone_chain_floor'


def test_the_upgrade_runs_the_probe_by_one_key_as_the_owner_of_the_copies() -> None:
    sql = _render('upgrade')
    assert 'SET ROLE' in sql
    assert PROBE in sql
    assert OVERLAP not in sql


def test_the_file_and_the_revision_hold_one_body() -> None:
    [body] = [
        s
        for s in txt_search.statements('functions')
        if 'FUNCTION txt.near_folds(' in s.split('\n', 1)[0] and s.startswith('CREATE OR REPLACE')
    ]
    assert ' '.join(body.split()) in _render('upgrade')


def test_the_downgrade_puts_the_overlap_read_of_0058_back() -> None:
    sql = _render('downgrade')
    assert OVERLAP in sql
    assert PROBE not in sql
