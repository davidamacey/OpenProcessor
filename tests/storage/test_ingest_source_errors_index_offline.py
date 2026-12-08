"""Revision 0050_ingest_source_errors_index rendered to SQL with no database: one partial index, built concurrently.

That the planner uses it is ``tests/db/test_ingest_source_errors_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.datasets import IngestSourceFile
from src.db.schema_check import code_head


if TYPE_CHECKING:
    from sqlalchemy import Table


MODULE = 'src.db.migrations.versions.0050_ingest_source_errors_index'
INDEX = 'ix_ingest_source_files_failed'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_follows_the_scan_queue_and_is_followed_by_the_graph() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0050_ingest_source_errors_index'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0049_library_scan_queue'
    assert code_head() == HEAD


def test_the_index_matches_the_errors_statement_where_and_order() -> None:
    sql = ' '.join(_render('upgrade').split())
    assert (
        f'CREATE INDEX CONCURRENTLY {INDEX} ON ingest_source_files '
        "(source_id, updated_at DESC, file_key) WHERE status = 'failed'"
    ) in sql


def test_the_downgrade_drops_it_concurrently() -> None:
    assert f'DROP INDEX CONCURRENTLY IF EXISTS {INDEX}' in _render('downgrade')


def test_the_model_declares_the_same_partial_index() -> None:
    index = next(i for i in cast('Table', IngestSourceFile.__table__).indexes if i.name == INDEX)
    assert [str(c) for c in index.expressions] == [
        'ingest_source_files.source_id',
        'updated_at DESC',
        'ingest_source_files.file_key',
    ]
    assert str(index.dialect_options['postgresql']['where']) == "status = 'failed'"
