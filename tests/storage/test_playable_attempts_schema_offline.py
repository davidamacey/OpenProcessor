"""Revision 0056_playable_attempts rendered to SQL with no database: the attempt count and the facts digest a
prepared version's row carries, and the model with the same columns (offline)."""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.library import VideoPlayable
from src.db.schema_check import code_head


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0056_playable_attempts'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_query_indexes_and_the_vector_key_cover_follows_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0056_playable_attempts'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0055_query_indexes'
    following = importlib.import_module('src.db.migrations.versions.0057_vector_key_cover')
    assert following.down_revision == module.revision
    assert code_head() == HEAD


def test_the_upgrade_adds_a_counted_default_and_a_nullable_digest() -> None:
    sql = _render('upgrade')
    assert (
        'ALTER TABLE video_playables ADD COLUMN attempts smallint NOT NULL DEFAULT 1, '
        'ADD COLUMN facts_digest text'
    ) in sql


def test_the_downgrade_drops_both_columns() -> None:
    sql = _render('downgrade')
    assert 'DROP COLUMN facts_digest' in sql
    assert 'DROP COLUMN attempts' in sql


def test_the_model_carries_both_columns() -> None:
    table = cast('Table', VideoPlayable.__table__)
    assert not table.columns['attempts'].nullable
    assert table.columns['facts_digest'].nullable
