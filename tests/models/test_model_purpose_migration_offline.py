"""Revision 0107_model_purpose adds the two columns an upload's model row carries (checked with no database).

The round trip on a real PostgreSQL 18 is ``tests/db/test_model_purpose_migration.py``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from src.db.base import Base
from src.domain import model_families


if TYPE_CHECKING:
    import pytest


def _module() -> Any:
    return importlib.import_module('src.db.migrations.versions.0107_model_purpose')


class _Op:
    """Stands in for ``alembic.op``: records what a revision asks for."""

    def __init__(self) -> None:
        self.columns: list[tuple[str, str, bool]] = []
        self.checks: list[tuple[str, str, str]] = []
        self.replaced: list[tuple[str, str, str]] = []
        self.dropped: list[tuple[str, str]] = []

    def f(self, name: str) -> str:
        return name

    def add_column(self, table: str, column: Any, *, if_not_exists: bool = False) -> None:
        assert if_not_exists, 'a rerun over a database at head must not fail'
        self.columns.append((table, column.name, column.nullable))

    def drop_constraint(self, name: str, table: str, *, type_: str, if_exists: bool) -> None:
        assert if_exists, 'dropped only if there'
        assert not self.checks, 'dropped before it is made again'
        self.replaced.append((name, table, type_))

    def create_check_constraint(self, name: str, table: str, condition: str) -> None:
        self.checks.append((name, table, condition))

    def drop_column(self, table: str, name: str) -> None:
        self.dropped.append((table, name))


def test_the_revision_follows_0106_and_fits_the_version_column() -> None:
    module = _module()

    assert module.revision == '0107_model_purpose'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0106_face_traits_stage'


def test_up_adds_two_nullable_columns_and_the_length_check_and_down_drops_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, op = _module(), _Op()
    monkeypatch.setattr(module, 'op', op)

    module.upgrade()
    module.downgrade()

    assert op.columns == [('models', 'purpose', True), ('models', 'source_sha256', True)]
    assert op.replaced == [('ck_models_purpose', 'models', 'check')]
    limit = model_families.PURPOSE_MAX_CHARS
    assert op.checks == [('ck_models_purpose', 'models', f'char_length(purpose) <= {limit}')]
    assert sorted(op.dropped) == [('models', 'purpose'), ('models', 'source_sha256')]


def test_the_mapped_table_has_the_columns_the_revision_adds() -> None:
    models = Base.metadata.tables['models']

    assert models.c.purpose.nullable
    assert models.c.source_sha256.nullable
