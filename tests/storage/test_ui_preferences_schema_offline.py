"""Revision 0052_ui_preferences rendered to SQL with no database: one ``jsonb`` object column on ``users`` with
a bounded check, and the model that carries the same (offline). The own-row policy that guards it is revision
0036's ``p_users_user``; the plans of its two statements are ``tests/db/test_accounts_plans.py`` (pending the
wave run)."""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.accounts import User
from src.db.schema_check import code_head


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0052_ui_preferences'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_follows_the_knowledge_graph_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0052_ui_preferences'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0051_knowledge_graph'
    assert code_head() == HEAD


def test_the_column_is_a_not_null_object_with_a_constant_default() -> None:
    sql = ' '.join(_render('upgrade').split())
    assert "ALTER TABLE users ADD COLUMN ui_preferences jsonb NOT NULL DEFAULT '{}'::jsonb" in sql


def test_the_check_keeps_it_an_object_of_at_most_four_kilobytes() -> None:
    sql = ' '.join(_render('upgrade').split())
    assert (
        'ADD CONSTRAINT ck_users_ui_preferences CHECK '
        "(jsonb_typeof(ui_preferences) = 'object' AND pg_column_size(ui_preferences) <= 4096)"
    ) in sql


def test_the_downgrade_drops_the_check_then_the_column() -> None:
    down = _render('downgrade')
    assert down.index('DROP CONSTRAINT ck_users_ui_preferences') < down.index(
        'DROP COLUMN ui_preferences'
    )


def test_the_model_carries_the_column_and_the_check() -> None:
    table = cast('Table', User.__table__)
    assert 'ui_preferences' in table.columns
    assert not table.columns['ui_preferences'].nullable
    assert 'ck_users_ui_preferences' in {c.name for c in table.constraints}
