"""Revision 0060_triton_model_residency rendered to SQL with no database (lane c-dep4): ``deployment_settings`` accepts
the key of the idle-unload markers, the model holds the same list, and the downgrade puts the four old keys back after
deleting the derived row. A server's answer is in ``tests/db/test_installed_catchup.py`` and ``test_migrations.py``
(pending the wave run)."""

from __future__ import annotations

import importlib
import io

from _released_names import revision_named
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.migrations.schema_0060 import apply
from src.db.models.projects import DEPLOYMENT_SETTING_KEYS


MODULE = 'src.db.migrations.versions.0060_triton_model_residency'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_plate_text_count_and_the_video_start_offset_follows_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0060_triton_model_residency'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == revision_named('0059')
    following = importlib.import_module('src.db.migrations.versions.0061_video_start_offset')
    assert following.down_revision == module.revision


def test_the_model_holds_exactly_the_list_the_revision_makes() -> None:
    # revision 0070 added a key after these; its own test pins the full list. Revision 0108 renames
    # this revision's key.
    at_head = tuple(
        'model_residency' if key == 'triton_model_residency' else key for key in apply.KEYS_0060
    )
    assert tuple(DEPLOYMENT_SETTING_KEYS)[: len(at_head)] == at_head


def test_the_upgrade_swaps_the_check_for_the_wider_list_and_validates_it() -> None:
    up = _render('upgrade')
    assert up.startswith(
        'ALTER TABLE deployment_settings DROP CONSTRAINT ck_deployment_settings_key'
    )
    assert "'triton_model_residency'" in up
    assert 'NOT VALID' in up
    assert up.rstrip(' ;').endswith('VALIDATE CONSTRAINT ck_deployment_settings_key')


def test_the_downgrade_deletes_the_derived_row_before_the_old_list_comes_back() -> None:
    down = _render('downgrade')
    delete = "DELETE FROM deployment_settings WHERE key = 'triton_model_residency'"
    assert down.startswith(delete)
    assert down.index(delete) < down.index('ADD CONSTRAINT ck_deployment_settings_key')
    assert "'triton_model_residency'" not in down.split('ADD CONSTRAINT', 1)[1]
