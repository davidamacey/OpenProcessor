"""Project delete knows the export folder in the store: it passes inside ``<store>/projects/<key>``."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, resources_for_new
from src.core.exceptions import RequestRejectedError
from src.services.projects.delete_paths import _project_scoped_dirs, _require_project_scoped_path


if TYPE_CHECKING:
    from pathlib import Path


def _record(lock_key: int | None) -> ProjectRecord:
    now = datetime.now(UTC).isoformat()
    return ProjectRecord(
        slug='alpha',
        display_name='alpha',
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new('alpha', base_curation_config(), lock_key=lock_key),
        lock_key=lock_key,
    )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / 'store'
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{directory}')
    return directory


def test_the_export_root_of_a_project_with_a_key_is_in_the_store(store: Path) -> None:
    record = _record(12)
    assert record.resources.export_root == store / 'projects/12/derived/exports'
    exports, *_ = _project_scoped_dirs(record)
    assert exports == (record.resources.export_root, store / 'projects', '12')


def test_a_delete_passes_with_the_store_export_root_and_refuses_a_path_outside(store: Path) -> None:
    record = _record(12)
    path, shared, name = _project_scoped_dirs(record)[0]
    _require_project_scoped_path(path, shared, name)
    for outside in (store / 'projects/13/derived/exports', store / 'projects', store.parent):
        with pytest.raises(RequestRejectedError):
            _require_project_scoped_path(outside, shared, name)


def test_a_record_without_a_key_keeps_the_data_root_layout(store: Path) -> None:
    record = _record(None)
    path, shared, name = _project_scoped_dirs(record)[0]
    assert (shared, name) != (store / 'projects', '12')
    assert name == 'alpha'
    _require_project_scoped_path(path, shared, name)
