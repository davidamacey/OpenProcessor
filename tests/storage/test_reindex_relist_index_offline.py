"""Revision 0062_reindex_relist_index rendered to SQL with no database: one partial index, built concurrently.

That the planner uses it is ``tests/db/test_relist_outcomes_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.embeddings import EmbeddingReindexRun


if TYPE_CHECKING:
    from sqlalchemy import Table


MODULE = 'src.db.migrations.versions.0062_reindex_relist_index'
INDEX = 'ix_embedding_reindex_runs_relist'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_follows_the_video_start_offset_and_the_chain_floor_follows_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0062_reindex_relist_index'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0061_video_start_offset'
    following = importlib.import_module('src.db.migrations.versions.0063_phone_chain_floor')
    assert following.down_revision == module.revision


def test_the_index_matches_the_relist_read_where_and_order() -> None:
    sql = ' '.join(_render('upgrade').split())
    assert (
        f'CREATE INDEX CONCURRENTLY {INDEX} ON embedding_reindex_runs '
        "(space_id, id DESC) WHERE mode = 'relist'"
    ) in sql


def test_the_downgrade_drops_it_concurrently() -> None:
    assert f'DROP INDEX CONCURRENTLY IF EXISTS {INDEX}' in _render('downgrade')


def test_the_model_declares_the_same_partial_index() -> None:
    index = next(i for i in cast('Table', EmbeddingReindexRun.__table__).indexes if i.name == INDEX)
    assert [str(c) for c in index.expressions] == [
        'embedding_reindex_runs.space_id',
        'id DESC',
    ]
    assert str(index.dialect_options['postgresql']['where']) == "mode = 'relist'"
