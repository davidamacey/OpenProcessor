"""Revision 0103_server_settings_key with no database: the two closed lists grow by one name each and the downgrade
puts them back, and the model and the domain list say the same.

The expectations are written out here, never read from the revision. That the checks accept the new row and the new
audit kind on a server is ``tests/db/test_server_settings_plan.py`` (``-m db``, pending the wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.projects import DEPLOYMENT_SETTING_KEYS
from src.db.schema_check import code_head
from src.domain.access import AUDIT_KINDS


MODULE = 'src.db.migrations.versions.0103_server_settings_key'
VERSIONS = Path('src/db/migrations/versions')
SETTING_KEYS = (
    'local_vlm_desired',
    'vlm_paused_for_training',
    'active_serving_profile',
    'upgrade_state',
    'triton_model_residency',
    'opentranscribe_link',
)


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def _list(sql: str, table: str) -> list[str]:
    """The names inside the ``ADD CONSTRAINT ck_<table>_... CHECK`` of ``table``, in order."""
    found = re.search(
        rf'ALTER TABLE {table} ADD CONSTRAINT \w+ CHECK \(([^;]*?)\)(?: NOT VALID)?;', sql
    )
    assert found, table
    return re.findall(r"'(\w+)'", found.group(1))


def test_the_revision_follows_0102_and_is_in_the_chain() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0103_server_settings_key'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0102_photo_machine_captions'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_upgrade_widens_both_lists_by_one_name_and_validates_them() -> None:
    up = _render('upgrade')
    assert _list(up, 'deployment_settings') == [*SETTING_KEYS, 'server_settings']
    assert _list(up, 'audit_events') == [*AUDIT_KINDS]
    assert AUDIT_KINDS[-1] == 'server_settings_changed'
    for table, name in (('deployment_settings', 'key'), ('audit_events', 'kind')):
        assert f'ALTER TABLE {table} VALIDATE CONSTRAINT ck_{table}_{name}' in up
    assert 'DELETE' not in up


def test_the_downgrade_deletes_the_settings_row_and_restores_both_lists() -> None:
    down = _render('downgrade')
    assert down.startswith("DELETE FROM deployment_settings WHERE key = 'server_settings'")
    assert _list(down, 'deployment_settings') == list(SETTING_KEYS)
    assert _list(down, 'audit_events') == [*AUDIT_KINDS[:-1]]
    assert 'ALTER TABLE deployment_settings VALIDATE CONSTRAINT' in down
    assert 'ALTER TABLE audit_events VALIDATE CONSTRAINT' not in down, (
        'the audit log is append only: rows of the new kind stay, so the old list goes back NOT VALID'
    )
    assert 'ck_audit_events_kind CHECK' in down
    assert ') NOT VALID' in down


def test_the_model_and_the_domain_list_name_the_new_values() -> None:
    # revision 0110 renames one key and adds none
    at_head = tuple(
        'model_residency' if key == 'triton_model_residency' else key
        for key in (*SETTING_KEYS, 'server_settings')
    )
    assert tuple(DEPLOYMENT_SETTING_KEYS)[: len(at_head)] == at_head  # later revisions add keys
    assert 'server_settings_changed' in AUDIT_KINDS
