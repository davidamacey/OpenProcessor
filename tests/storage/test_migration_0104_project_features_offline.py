"""Revision 0104_project_features with no database: one nullable jsonb column on ``project_settings``, dropped again
by the downgrade, and the model and the repository say the same.

The expectations are written out here, never read from the revision. That the column exists on a migrated server and
the plan of the features read is ``tests/db/test_project_features_plan.py`` (``-m db``, pending the wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.config import ProjectSettings
from src.db.repos.settings import SETTINGS_COLUMNS, SettingsRow
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0104_project_features'
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_0103_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0104_project_features' == HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0103_server_settings_key'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_upgrade_adds_one_nullable_jsonb_column_and_the_downgrade_drops_it() -> None:
    assert _render('upgrade') == 'ALTER TABLE project_settings ADD COLUMN features JSONB;'
    assert _render('downgrade') == 'ALTER TABLE project_settings DROP COLUMN features;'


def test_the_model_and_the_repository_carry_the_column() -> None:
    column = ProjectSettings.__table__.c.features
    assert column.nullable
    assert column.type.__class__.__name__ == 'JSONB'
    assert 'features' in SETTINGS_COLUMNS
    assert 'features' in SettingsRow.__dataclass_fields__
