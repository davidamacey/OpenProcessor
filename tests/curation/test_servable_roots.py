"""The kept originals of the bound project are servable; the roots a folder run walks are not changed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _default_record import DEFAULT_RECORD

from src.clients.photo_path_keys import originals_dir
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


def test_a_photo_is_found_by_its_key_through_the_store(
    store: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.config import curation_accessors
    from src.core.exceptions import RequestRejectedError
    from src.services.curation.image_serving import derived_photo

    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    monkeypatch.setenv('OP_SOURCE_ROOT', str(tmp_path / 'photos'))
    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    kept = f'store/projects/12/originals/ab/{SHA}'
    in_place = 'source/source_root/a/b.jpg'
    copy = 'source/project_state/twelve/uploads/datasets/ab12/x.jpg'
    for key, expected in (
        (kept, store / 'projects' / '12' / 'originals' / 'ab' / SHA),
        (in_place, tmp_path / 'photos' / 'a' / 'b.jpg'),
        (
            copy,
            tmp_path / 'state' / 'projects' / 'twelve' / 'uploads' / 'datasets' / 'ab12' / 'x.jpg',
        ),
    ):
        source: Any = SimpleNamespace(
            image_id='i',
            storage_key=key,
            content_sha256=None,
            size_bytes=1,
            imohash='ab' * 16,
            media_kind='photo',
            locked=False,
        )
        assert derived_photo(source).image_path == str(expected)
    source = SimpleNamespace(
        image_id='i', storage_key='source/nowhere/a.jpg', content_sha256=None, locked=False
    )
    with pytest.raises(RequestRejectedError, match='not reachable'):
        derived_photo(source)
