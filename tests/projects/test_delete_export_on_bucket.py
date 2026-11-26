"""Project delete with the store on a bucket: the exports folder is the scratch build folder, which may
not exist, and a path outside the scratch root is refused. The bucket's own prefix is not this module's."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from fixtures.fake_bucket import use_bucket_store

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, resources_for_new
from src.core.exceptions import RequestRejectedError
from src.services.projects import delete_paths
from src.services.projects.delete_paths import _project_scoped_dirs, _require_project_scoped_path


if TYPE_CHECKING:
    from pathlib import Path


def _record(lock_key: int) -> ProjectRecord:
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
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _client, root = use_bucket_store(monkeypatch, tmp_path)
    return root


def test_the_export_root_of_a_bucket_project_is_the_scratch_build_folder(scratch: Path) -> None:
    record = _record(12)
    assert record.resources.export_root == scratch / 'projects/12/exports'
    exports, *_ = _project_scoped_dirs(record)
    assert exports == (record.resources.export_root, scratch / 'projects', '12')


def test_a_delete_passes_with_no_scratch_folder_and_refuses_a_path_outside_it(
    scratch: Path,
) -> None:
    record = _record(12)
    path, shared, name = _project_scoped_dirs(record)[0]
    assert not path.exists()
    _require_project_scoped_path(path, shared, name)
    for outside in (scratch / 'projects/13/exports', scratch / 'projects', scratch.parent):
        with pytest.raises(RequestRejectedError):
            _require_project_scoped_path(outside, shared, name)


@pytest.mark.asyncio
async def test_removing_the_directories_ignores_a_scratch_folder_that_is_not_there(
    scratch: Path,
) -> None:
    record = _record(12)
    build = record.resources.export_root / '20260101T000000Z'
    build.mkdir(parents=True)
    (build / 'manifest.json').write_text('{}')

    await delete_paths._delete_dirs(record)
    assert not record.resources.export_root.exists()

    await delete_paths._delete_dirs(record)  # a second run finds nothing and passes
    assert scratch.is_dir()
