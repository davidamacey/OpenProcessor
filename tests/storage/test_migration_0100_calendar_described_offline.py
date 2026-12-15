"""Revision 0100_calendar_described with no database: one partial index built without blocking writes, the downgrade
drops it, and the model matches.

The expectations are written out here, never read from the revision. What needs a server (the SQL running, the plan
of ``library_calendar.clear_descriptions`` as the application role) is ``tests/db/test_migrations.py`` and
``tests/db/test_library_calendar_site_plans.py``.
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0100_calendar_described'
VERSIONS = Path('src/db/migrations/versions')
INDEX = 'ix_calendar_events_described'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_chains_on_0099_and_the_head_is_reached_from_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0100_calendar_described' != HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0099_drop_unbuilt_research'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_index_is_built_without_blocking_writes() -> None:
    up = _render('upgrade')
    assert (
        f'CREATE INDEX CONCURRENTLY {INDEX} ON calendar_events (project_id) '
        'WHERE description IS NOT NULL'
    ) in up
    assert f'DROP INDEX CONCURRENTLY IF EXISTS {INDEX}' in up
    assert "SET lock_timeout = '60s'" in up


def test_the_downgrade_drops_the_index() -> None:
    down = _render('downgrade')
    assert f'DROP INDEX CONCURRENTLY IF EXISTS {INDEX}' in down
    assert 'CREATE' not in down


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0100') / 'changes.py').read_text()
    assert 'src.db.models' not in text
    assert 'src.domain' not in text, 'a released revision keeps what it did: names are written out'


def test_the_model_holds_the_partial_index() -> None:
    index = next(i for i in Base.metadata.tables['calendar_events'].indexes if i.name == INDEX)
    assert [c.name for c in index.columns] == ['project_id']
    assert str(index.dialect_options['postgresql']['where']) == 'description IS NOT NULL'
