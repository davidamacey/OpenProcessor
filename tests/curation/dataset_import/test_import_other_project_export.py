"""An export this deployment wrote is importable into any of its projects (read-only)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.services.curation.dataset_import.paths import dataset_path_guard


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / 'projects'
    root.mkdir()
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(root))
    return root


def test_a_path_under_another_projects_export_root_passes(data_root: Path) -> None:
    export = data_root / 'project-a' / 'exports' / 'yolo' / 'v1'
    export.mkdir(parents=True)
    assert dataset_path_guard()(export)
    assert dataset_path_guard()(data_root / 'project-a' / 'exports')


def test_a_path_in_a_project_data_root_outside_exports_is_refused(data_root: Path) -> None:
    for sub in ('bakeoff_eval', 'class_registry', 'exports_old'):
        (data_root / 'project-a' / sub).mkdir(parents=True)
        assert not dataset_path_guard()(data_root / 'project-a' / sub)
    assert not dataset_path_guard()(data_root / 'exports')
    assert not dataset_path_guard()(data_root / 'project-a')


def test_dot_dot_out_of_an_export_root_is_refused(data_root: Path, tmp_path: Path) -> None:
    (data_root / 'project-a' / 'exports').mkdir(parents=True)
    (data_root / 'project-a' / 'bakeoff_eval').mkdir()
    assert not dataset_path_guard()(data_root / 'project-a' / 'exports' / '..' / 'bakeoff_eval')


def test_a_symlink_from_an_export_root_to_outside_is_refused(
    data_root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / 'outside'
    outside.mkdir()
    exports = data_root / 'project-a' / 'exports'
    exports.mkdir(parents=True)
    (exports / 'link').symlink_to(outside)
    assert not dataset_path_guard()(exports / 'link')
    assert not dataset_path_guard()(exports / 'link' / 'x.jpg')
