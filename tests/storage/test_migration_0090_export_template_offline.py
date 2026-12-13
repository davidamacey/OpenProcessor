"""Revision 0090_export_template_kind with no database (plan 17 section 9, card CQ4): the closed list of
``config_documents.kind`` is made again with the new kind, the downgrade puts the old list back ``NOT VALID``, and the
model's list is the revision's.

Pending the wave run: ``tests/db/test_migrations.py`` (one head, upgrade, downgrade) on a PostgreSQL 18.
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

from src.db.migrations.schema_0090 import changes
from src.db.models.config import CONFIG_KINDS
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0090_export_template_kind'
VERSIONS = Path('src/db/migrations/versions')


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
    return ' '.join(_render('upgrade').split())


@cache
def downgrade_sql() -> str:
    return ' '.join(_render('downgrade').split())


def test_the_revision_chains_on_0089_and_is_followed_by_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0090_export_template_kind' != HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0089_expressions_stage'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    # 0091 and later chain on it: the head of the code reaches 0090 through the later down_revisions
    assert code_head() == HEAD != module.revision
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_model_list_is_the_revisions_and_the_kind_is_new() -> None:
    assert changes.CONFIG_KINDS_0090 == CONFIG_KINDS
    assert set(changes.CONFIG_KINDS_0090) - set(changes.CONFIG_KINDS_0089) == {'export_template'}


def test_the_upgrade_makes_the_check_again_with_the_new_kind_and_validates_it() -> None:
    up = upgrade_sql()
    assert "SET LOCAL lock_timeout = '60s'" in up
    assert 'ALTER TABLE config_documents DROP CONSTRAINT ck_config_documents_kind' in up
    added = re.search(r'ADD CONSTRAINT ck_config_documents_kind CHECK \((.*?)\) NOT VALID', up)
    assert added is not None
    assert "'export_template'" in added.group(1)
    assert 'VALIDATE CONSTRAINT ck_config_documents_kind' in up


def test_the_downgrade_puts_the_old_list_back_not_valid() -> None:
    down = downgrade_sql()
    added = re.search(r'ADD CONSTRAINT ck_config_documents_kind CHECK \((.*?)\) NOT VALID', down)
    assert added is not None
    assert "'export_template'" not in added.group(1)
    assert "'library_automation'" in added.group(1)
    assert 'VALIDATE' not in down
