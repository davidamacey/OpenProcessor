"""Revision 0032_understanding_indexes rendered to SQL with no database, against the plan of its card.

The expectations are written here from chapter 10 INTERFACE section 13, never read from the migration. That the
indexes build and serve their statements needs a server: ``tests/db/test_understand_plans.py`` (pending the wave).
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0032_understanding_indexes'
VERSIONS = Path('src/db/migrations/versions')
CAMERA = (
    'CREATE INDEX CONCURRENTLY ix_photo_capture_camera ON photo_capture '
    '(project_id, camera_make, camera_model) WHERE camera_model IS NOT NULL'
)
RESULT_AGE = (
    'CREATE INDEX CONCURRENTLY ix_jobs_result_age ON jobs (kind, finished_at) '
    'WHERE result IS NOT NULL'
)


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_chains_on_chapter_9s_head_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0032_understanding_indexes'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision == '0031_library_completeness'
    assert module.down_revision in named
    later = ScriptDirectory.from_config(migrate.alembic_config()).get_revision('0033_probe_queue')
    assert later is not None
    assert later.down_revision == module.revision
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_the_upgrade_builds_exactly_the_two_planned_indexes_concurrently() -> None:
    sql = _render('upgrade')
    assert re.findall(r'CREATE [^;]*;', sql) == [CAMERA + ';', RESULT_AGE + ';']
    assert 'ALTER TABLE' not in sql
    assert 'CREATE TABLE' not in sql


def test_the_downgrade_drops_both_concurrently() -> None:
    sql = _render('downgrade')
    assert re.findall(r'DROP INDEX CONCURRENTLY IF EXISTS (\w+);', sql) == [
        'ix_jobs_result_age',
        'ix_photo_capture_camera',
    ]
    assert 'CREATE' not in sql


def test_the_models_carry_the_same_two_partial_indexes() -> None:
    def spec(table: str, name: str) -> tuple[list[str], str]:
        index = next(i for i in Base.metadata.tables[table].indexes if i.name == name)
        where = index.dialect_options['postgresql']['where']
        return [c.name for c in index.columns], str(where)

    assert spec('photo_capture', 'ix_photo_capture_camera') == (
        ['project_id', 'camera_make', 'camera_model'],
        'camera_model IS NOT NULL',
    )
    assert spec('jobs', 'ix_jobs_result_age') == (['kind', 'finished_at'], 'result IS NOT NULL')
