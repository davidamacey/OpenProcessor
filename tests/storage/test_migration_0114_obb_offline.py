"""Revision 0114_obb_stage_and_column with no database: the order of the statements, the check added without a scan
and validated outside the transaction, the stored stage key, and the model the column must match.

The run on a PostgreSQL 18 with stored documents is ``tests/db/test_obb_stage_migration.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from sqlalchemy import CheckConstraint

from src.db.base import Base
from src.db.migrations.schema_0114 import apply, changes
from src.db.models.items import Detection
from src.domain.processing_choice import FAMILIES, STAGES


if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest


MODULE = importlib.import_module('src.db.migrations.versions.0114_obb_stage_and_column')
BEGIN, END = '<autocommit block>', '</autocommit block>'


class _Op:
    """``alembic.op`` as far as the revision uses it, recording every statement in order."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def execute(self, statement: Any) -> None:
        self.calls.append(str(statement))

    def get_bind(self) -> _Op:
        return self

    def get_context(self) -> _Op:
        return self

    @contextmanager
    def autocommit_block(self) -> Iterator[None]:
        self.calls.append(BEGIN)
        yield
        self.calls.append(END)


def _run(monkeypatch: pytest.MonkeyPatch, step: str) -> list[str]:
    op = _Op()
    monkeypatch.setattr(apply, 'op', op)
    getattr(MODULE, step)()
    return op.calls


def test_the_revision_follows_0113_and_fits_the_version_column() -> None:
    assert MODULE.revision == '0114_obb_stage_and_column'
    assert len(MODULE.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert MODULE.down_revision == '0113_classify_stage'


def test_the_check_is_added_without_a_scan_and_validated_outside_the_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _run(monkeypatch, 'upgrade')
    added = next(i for i, s in enumerate(calls) if 'ADD CONSTRAINT ck_detections_obb' in s)
    validated = next(i for i, s in enumerate(calls) if 'VALIDATE CONSTRAINT ck_detections_obb' in s)
    assert calls[added].endswith('NOT VALID')
    assert 'cardinality(obb) = 8' in calls[added]
    assert calls[0].startswith('SET LOCAL lock_timeout')
    assert added < calls.index(BEGIN) < validated < calls.index(END)
    # the block commits, so the row update after it needs the wait bounded again
    update = next(i for i, s in enumerate(calls) if 'project_settings' in s)
    assert any(s.startswith('SET LOCAL lock_timeout') for s in calls[calls.index(END) : update])
    assert any('ADD COLUMN IF NOT EXISTS obb real[] NULL' in s for s in calls[:added])


def test_the_stage_key_is_added_off_once_and_dropped_by_the_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    up, down = _run(monkeypatch, 'upgrade'), _run(monkeypatch, 'downgrade')
    [add] = [s for s in up if 'project_settings' in s]
    assert "'{stages,obb}', 'false'::jsonb" in add
    assert "NOT (processing -> 'stages' ? 'obb')" in add
    assert 'revision = revision + 1' in add
    [drop] = [s for s in down if 'project_settings' in s]
    assert "- 'obb'" in drop
    assert any('DROP COLUMN IF EXISTS obb' in s for s in down)
    assert down.index(drop) < next(i for i, s in enumerate(down) if 'DROP COLUMN' in s)


def test_the_stage_it_adds_is_a_stored_key_of_the_live_choice_and_in_no_preset() -> None:
    assert 'obb' in STAGES
    assert all('obb' not in family.switched for family in FAMILIES.values())


def test_the_model_has_the_column_and_the_same_check() -> None:
    column = Detection.__table__.c.obb
    assert column.nullable
    [check] = [
        c
        for c in Base.metadata.tables[Detection.__tablename__].constraints
        if isinstance(c, CheckConstraint) and str(c.name).endswith('obb')
    ]
    assert str(check.sqltext) == 'obb IS NULL OR cardinality(obb) = 8'
    assert changes.CHECK == 'ck_detections_obb' == str(check.name)
