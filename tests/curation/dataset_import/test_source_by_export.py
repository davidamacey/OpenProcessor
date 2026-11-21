"""A dataset import names an export of this deployment by ``{project, profile_name, export_name}``;
the server resolves its folder and records the name, never the store path."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING

import pytest
from _default_record import DEFAULT_RECORD
from _fake_project_registry import StaticProjectRegistry, default_project_record
from pydantic import ValidationError

from src.schemas.curation.exports import ExportRef, ExportSourceRef
from src.services.curation.dataset_import.options import DatasetSource
from src.services.curation.dataset_import.paths import source_label, source_root
from src.services.curation.dataset_import.scan import scan_dataset
from src.services.curation.export_support import ExportNotFoundError, export_path, exports_key
from src.services.projects.registry import set_project_registry


if TYPE_CHECKING:
    from pathlib import Path

    from src.config.projects import ProjectRecord


pytestmark = pytest.mark.usefixtures('export_store')


def _owner(slug: str, key: int, status: str = 'active') -> ProjectRecord:
    return dataclasses.replace(default_project_record(), slug=slug, lock_key=key, status=status)


def _export(key: int, *parts: str) -> Path:
    folder = export_path(exports_key(*parts, project_key=key), write=True)
    (folder / 'labels' / 'train').mkdir(parents=True)
    (folder / 'images' / 'train').mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({}), encoding='utf-8')
    (folder / 'data.yaml').write_text('train: images/train\nnames:\n  0: widget\n')
    (folder / 'images' / 'train' / 'a.jpg').write_bytes(b'\xff\xd8\xff\xdb' + b'0' * 16)
    (folder / 'labels' / 'train' / 'a.txt').write_text('0 0.5 0.5 0.2 0.2\n')
    return folder


@pytest.fixture(autouse=True)
def registry(monkeypatch: pytest.MonkeyPatch) -> StaticProjectRegistry:
    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', 1)
    reg = StaticProjectRegistry(
        [
            _owner('default', 1),
            _owner('beta', 2),
            _owner('old', 3, 'archived'),
            _owner('going', 4, 'deleting'),
        ]
    )
    set_project_registry(reg)
    yield reg
    set_project_registry(None)


def _source(project: str, name: str = 'v1', profile: str | None = None) -> DatasetSource:
    return DatasetSource(
        export=ExportSourceRef(project=project, profile_name=profile, export_name=name)
    )


def test_a_source_names_exactly_one_of_path_and_export() -> None:
    ref = ExportSourceRef(project='default', export_name='v1')
    with pytest.raises(ValidationError):
        DatasetSource(path='/data/x', export=ref)
    with pytest.raises(ValidationError):
        DatasetSource()
    assert DatasetSource(path='/data/x').export is None


def test_an_export_of_the_bound_project_and_of_another_active_project_resolve() -> None:
    mine = _export(1, 'v1')
    theirs = _export(2, 'plates', 'v1')

    assert source_root(_source('default')) == mine
    assert source_root(_source('beta', profile='plates')) == theirs


def test_an_archived_owner_works_and_a_deleting_or_unknown_one_does_not() -> None:
    archived = _export(3, 'v1')
    _export(4, 'v1')

    assert source_root(_source('old')) == archived
    for project in ('going', 'nobody'):
        with pytest.raises(ExportNotFoundError):
            source_root(_source(project))


def test_a_ref_that_is_no_export_of_that_project_is_not_found() -> None:
    _export(2, 'v1')

    with pytest.raises(ExportNotFoundError):
        source_root(_source('default'))  # beta's v1 is not default's
    with pytest.raises(ExportNotFoundError):
        source_root(_source('beta', name='nope'))


def test_the_path_form_is_unchanged() -> None:
    assert source_root(DatasetSource(path='/data/source/widgets')).as_posix() == (
        '/data/source/widgets'
    )
    assert source_label(DatasetSource(path='/data/source/widgets')) == '/data/source/widgets'


def test_the_recorded_source_is_the_name_never_the_store_path() -> None:
    folder = _export(2, 'plates', 'v1')

    label = source_label(_source('beta', profile='plates'))

    assert label == 'export:beta/plates/v1'
    assert str(folder.parent) not in label
    assert source_label(_source('default')) == 'export:default/-/v1'


@pytest.mark.asyncio
async def test_a_scan_of_an_export_source_reads_that_folder() -> None:
    _export(2, 'plates', 'v1')

    scan = await scan_dataset(_source('beta', profile='plates'), path_guard=lambda _p: True)

    assert [e.source_stem for e in scan.entries] == ['a']


@pytest.mark.asyncio
async def test_the_path_guard_still_runs_on_the_resolved_folder() -> None:
    from src.services.curation.dataset_import.paths import DatasetPathNotAllowedError

    _export(2, 'v1')

    with pytest.raises(DatasetPathNotAllowedError):
        await scan_dataset(_source('beta'), path_guard=lambda _p: False)


def test_an_export_ref_is_not_a_client_built_path() -> None:
    with pytest.raises(ValidationError):
        ExportSourceRef(project='beta', export_name='../v1')
    assert ExportRef(export_name='v1').profile_name is None


@pytest.mark.asyncio
async def test_the_route_answers_422_export_not_found_for_a_ref_the_project_cannot_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from src.routers.curation import datasets as routes
    from src.services.curation.dataset_import.options import DatasetPreviewRequest

    async def prepare(request: DatasetPreviewRequest, _view: object, *, path_guard: object) -> None:
        await scan_dataset(request.source, path_guard=lambda _p: True)

    monkeypatch.setattr(routes, 'prepare_import', prepare)
    monkeypatch.setattr(routes, 'pin_project_view', lambda snapshot: snapshot)

    with pytest.raises(HTTPException) as caught:
        await routes._prepare(
            DatasetPreviewRequest(source=_source('going')),
            AsyncMock(),
        )

    assert caught.value.status_code == 422
    assert caught.value.detail['error'] == 'export_not_found'  # type: ignore[index]
    assert 'going' in caught.value.detail['message']  # type: ignore[index]
