"""Revision 0087_box_quality: the statements and the models agree, checked with no database.

Pending the wave run: ``tests/db/test_migration_0087.py`` and the plan tests of both box filters, on a PostgreSQL 18.
"""

from __future__ import annotations

import importlib

import pytest

from src.db.base import Base
from src.db.migrations import concurrent
from src.db.migrations.schema_0087 import apply, changes
from src.db.models.boxes import RegionBox
from src.db.models.items import Detection


MODULE = importlib.import_module('src.db.migrations.versions.0087_box_quality')


@pytest.fixture
def executed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    log: list[str] = []
    monkeypatch.setattr(apply.op, 'execute', log.append)
    monkeypatch.setattr(
        concurrent,
        'build_index',
        lambda name, create: log.append(f'BUILD {name}: {create}'),
    )
    monkeypatch.setattr(concurrent, 'drop_index', lambda name: log.append(f'DROP {name}'))
    return log


def test_the_revision_follows_0086() -> None:
    assert MODULE.revision == '0087_box_quality'
    assert MODULE.down_revision == '0086_copy_text_searchable'


def test_the_upgrade_adds_columns_then_builds_both_indexes_concurrently(
    executed: list[str],
) -> None:
    apply.upgrade_all()
    assert executed[0].startswith('SET LOCAL lock_timeout')
    assert executed[1:6] == list(changes.ADD_COLUMNS)
    assert all('IF NOT EXISTS' in s for s in executed[1:6])
    assert executed[6].startswith('BUILD ix_detections_exposure: CREATE INDEX CONCURRENTLY')
    assert 'greatest(exposure_dark, exposure_bright)' in executed[6]
    assert executed[7].startswith('BUILD ix_detections_sharpness: CREATE INDEX CONCURRENTLY')
    assert 'blur_lap_var' in executed[7]


def test_the_downgrade_drops_the_indexes_before_the_columns(executed: list[str]) -> None:
    apply.downgrade_all()
    assert executed[:2] == ['DROP ix_detections_sharpness', 'DROP ix_detections_exposure']
    assert executed[3:] == list(changes.DROP_COLUMNS)
    assert all('IF EXISTS' in s for s in executed[3:])


def test_the_models_carry_the_added_columns() -> None:
    assert {'exposure_dark', 'exposure_bright'} <= set(Detection.__table__.columns.keys())
    assert {'sharpness', 'exposure_dark', 'exposure_bright'} <= set(
        RegionBox.__table__.columns.keys()
    )
    names = {i.name for i in Base.metadata.tables['detections'].indexes}
    assert {'ix_detections_exposure', 'ix_detections_sharpness'} <= names
