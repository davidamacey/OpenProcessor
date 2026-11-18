"""The kept originals of the bound project are servable; the roots a folder run walks are not changed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _default_record import DEFAULT_RECORD

from src.clients.photo_path import originals_dir
from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import resources_for_new
from src.config.storage import configured_source_roots
from src.routers.curation.ingest_bulk import bulk_ingest_config
from src.services.curation.image_serving import is_servable_image_path, source_root_name


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

SHA = 'ab' + '0' * 62


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / 'store'
    directory.mkdir()
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{directory}')
    return directory


def _original(store: Path, project_key: int) -> str:
    return str(store / 'projects' / str(project_key) / 'originals' / 'ab' / SHA)


@pytest.fixture
def project_12() -> Iterator[None]:
    resources = resources_for_new('twelve', base_curation_config())
    record: Any = SimpleNamespace(slug='twelve', lock_key=12, resources=resources)
    with bind_project(record):
        yield


@pytest.mark.usefixtures('project_12')
def test_an_original_of_the_bound_project_is_servable_and_another_projects_is_not(
    store: Path,
) -> None:
    assert is_servable_image_path(_original(store, 12))
    assert not is_servable_image_path(_original(store, 13))
    kept = originals_dir(12)
    assert kept is not None
    assert source_root_name(kept) == 'store'


def test_with_no_project_key_nothing_under_the_store_is_servable(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a record with no lock_key (the curation tests give the default one a key): fail closed
    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', None)
    assert not is_servable_image_path(_original(store, 12))


@pytest.mark.usefixtures('project_12')
def test_a_store_that_is_not_a_local_folder_serves_nothing_from_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://bucket')
    assert not is_servable_image_path(str(tmp_path / 'projects/12/originals/ab' / SHA))


@pytest.mark.asyncio
@pytest.mark.usefixtures('project_12')
async def test_a_folder_run_is_never_pointed_at_the_originals(store: Path) -> None:
    kept = originals_dir(12)
    listed = (await bulk_ingest_config()).source_roots
    assert str(kept) not in listed
    assert listed == [str(r) for r in configured_source_roots()]
