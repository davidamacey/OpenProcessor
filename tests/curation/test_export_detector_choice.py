"""The training-set detector choice applies to every export (multi-class, preview, single-class in
item and in region mode): the exporter resolves it once, passes its analyser ids to the manifest it
reads and records the served ids in the export's ``manifest.json``.

Offline: ``FakeExportSource`` drops a row whose ``detector_analyser_id`` is in the ids it was asked
to leave out, as ``detector_in_clause`` does in SQL. The statements are checked by
``tests/curation/test_export_reads.py`` and the rows by ``tests/db/test_training_set_export.py``.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from _export_source_fake import FakeExportSource, rows_from_docs
from fastapi import HTTPException

from curation.export_fakes import make_item, make_region_item, make_registry, single_class_service
from src.config import CurationConfig
from src.config.region_state import RegionStatus
from src.domain.training_choice import TrainingChoiceInvalidError
from src.routers.curation import export as export_routes, export_single_class as single_routes
from src.routers.curation._export_models import ExportSingleClassRequest, ExportYoloRequest
from src.services.classes.registry import ClassRegistry
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_models import SingleClassExportProfile
from src.services.curation.training_set import UnknownDetectorError
from tests._fake_args import fake_as, fake_session


pytestmark = pytest.mark.usefixtures('export_store')

A, B = 'yolo11n@1', 'yolo11n@2'
ANALYSERS = {A: 1, B: 2}


def _docs() -> list[dict[str, Any]]:
    """Four objects boxed by detector A, three by B and one with no detector (a person's box)."""
    return [
        *[{**make_item(i, i % 2), 'detector_analyser_id': 1} for i in range(4)],
        *[{**make_item(10 + i, i % 2), 'detector_analyser_id': 2} for i in range(3)],
        {**make_item(20, 0), 'detector_analyser_id': None},
    ]


def _service(tmp_path: Path, source: FakeExportSource) -> GenericYoloExportService:
    cfg = CurationConfig(export_root=tmp_path / 'exports', export_keep_last=0)
    return GenericYoloExportService(
        source, config=cfg, registry=make_registry(tmp_path / 'registry', ['car', 'truck'])
    )


def _source(**kwargs: Any) -> FakeExportSource:
    return FakeExportSource(rows_from_docs(_docs()), analysers=ANALYSERS, **kwargs)


def _manifest(result: Any) -> dict[str, Any]:
    return json.loads((Path(result.export_dir) / 'manifest.json').read_text())


@pytest.mark.asyncio
async def test_a_switched_off_detector_has_none_of_its_objects_in_the_dataset(
    tmp_path: Path,
) -> None:
    source = _source(saved_excluded=[B])
    result = await _service(tmp_path, source).export_dataset(copy_images=False)
    assert source.manifest_ids == [(2,)]
    assert result.object_count == 5  # A's four and the object with no detector
    assert _manifest(result)['excluded_detectors'] == [B]
    labels = ''.join(p.read_text() for p in Path(result.export_dir).glob('labels/*/*.txt'))
    assert len(labels.splitlines()) == 5


@pytest.mark.asyncio
async def test_with_the_detector_switched_on_its_objects_are_exported(tmp_path: Path) -> None:
    source = _source()
    result = await _service(tmp_path, source).export_dataset(copy_images=False)
    assert source.manifest_ids == [()]
    assert result.object_count == 8
    assert _manifest(result)['excluded_detectors'] == []


@pytest.mark.asyncio
async def test_the_requests_own_choice_wins_for_that_export_only(tmp_path: Path) -> None:
    source = _source(saved_excluded=[B])
    service = _service(tmp_path, source)
    result = await service.export_dataset(copy_images=False, excluded_detectors=[A])
    assert result.object_count == 4  # B's three and the object with no detector
    assert _manifest(result)['excluded_detectors'] == [A]
    assert source.resolved == [(A,)]
    every_detector_in = await service.export_dataset(copy_images=False, excluded_detectors=[])
    assert every_detector_in.object_count == 8
    saved_again = await service.export_dataset(copy_images=False)
    assert saved_again.object_count == 5
    assert source.resolved == [(A,), (), None]


@pytest.mark.asyncio
async def test_the_preview_counts_what_the_export_writes(tmp_path: Path) -> None:
    service = _service(tmp_path, _source(saved_excluded=[B]))
    assert (await service.preview_dataset()).object_count == 5
    assert (await service.preview_dataset(excluded_detectors=[])).object_count == 8


@pytest.mark.asyncio
async def test_an_unknown_detector_id_names_itself_and_writes_nothing(
    tmp_path: Path, export_store: Path
) -> None:
    source = _source()
    with pytest.raises(UnknownDetectorError, match='ghost@9') as refused:
        await _service(tmp_path, source).export_dataset(
            copy_images=False, excluded_detectors=['ghost@9']
        )
    assert refused.value.unknown == ['ghost@9']
    assert source.manifest_ids == []
    assert not list(export_store.rglob('manifest.json'))


class _InvalidChoice(FakeExportSource):
    async def resolve_choice(self, override: Any) -> Any:
        msg = 'the stored choice does not parse'
        raise TrainingChoiceInvalidError(msg)


@pytest.mark.asyncio
async def test_an_unreadable_saved_choice_refuses_the_export_and_the_preview(
    tmp_path: Path, export_store: Path
) -> None:
    service = _service(tmp_path, _InvalidChoice(rows_from_docs(_docs())))
    with pytest.raises(TrainingChoiceInvalidError):
        await service.export_dataset(copy_images=False)
    with pytest.raises(TrainingChoiceInvalidError):
        await service.preview_dataset()
    assert not list(export_store.rglob('manifest.json'))


@pytest.mark.asyncio
async def test_a_single_class_item_export_follows_the_choice(tmp_path: Path) -> None:
    profile = SingleClassExportProfile(class_ids=(0, 1), box_source='item')
    service = single_class_service(tmp_path, _docs(), profile, names=['car', 'truck'])
    service.source.analysers, service.source.saved_excluded = dict(ANALYSERS), (B,)
    result = await service.export(copy_images=False)
    assert service.source.manifest_ids == [(2,)]
    assert json.loads((Path(result.export_dir) / 'manifest.json').read_text())[
        'excluded_detectors'
    ] == [B]


@pytest.mark.asyncio
async def test_a_single_class_region_export_follows_the_choice_too(tmp_path: Path) -> None:
    docs = [
        {**make_region_item(i, RegionStatus.DETECTED, region_bbox=[0.4, 0.4, 0.5, 0.45]), **d}
        for i, d in enumerate(({'detector_analyser_id': 1}, {'detector_analyser_id': 2}))
    ]
    profile = SingleClassExportProfile(box_source='region', excluded_detectors=(B,))
    service = single_class_service(tmp_path, docs, profile)
    service.source.analysers = dict(ANALYSERS)
    result = await service.export(empty_bg_ratio=0.0, copy_images=False)
    (call,) = service.source.region_calls
    assert call['excluded_detector_ids'] == [2]
    assert result.positive_images == 1  # the profile's own choice beat the (empty) saved one
    assert json.loads((Path(result.export_dir) / 'manifest.json').read_text())[
        'excluded_detectors'
    ] == [B]


def _refusing(error: Exception):
    async def refuse(self: Any, **_kwargs: Any) -> Any:
        raise error

    return refuse


@pytest.mark.asyncio
@pytest.mark.parametrize('route', ['export', 'preview', 'single_class'])
async def test_an_unknown_detector_id_is_a_422_that_lists_the_valid_ids(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    monkeypatch.setattr(export_routes, 'current_project_id', lambda: uuid.UUID(int=5))
    monkeypatch.setattr(single_routes, 'current_project_id', lambda: uuid.UUID(int=5))
    refuse = _refusing(UnknownDetectorError(['ghost@9'], [A, B]))
    monkeypatch.setattr(GenericYoloExportService, 'export_dataset', refuse)
    monkeypatch.setattr(GenericYoloExportService, 'preview_dataset', refuse)
    monkeypatch.setattr(single_routes.SingleClassExportService, 'export', refuse)
    calls = {
        'export': lambda: export_routes.export_yolo(
            ExportYoloRequest(excluded_detectors=['ghost@9']),
            fake_session(),
            fake_as(ClassRegistry, None),
        ),
        'preview': lambda: export_routes.preview_export_yolo(
            ExportYoloRequest(excluded_detectors=['ghost@9']),
            fake_session(),
        ),
        'single_class': lambda: single_routes.export_single_class(
            ExportSingleClassRequest(class_ids=[0], excluded_detectors=['ghost@9']),
            fake_session(),
        ),
    }
    with pytest.raises(HTTPException) as caught:
        await calls[route]()
    detail: Any = caught.value.detail
    assert caught.value.status_code == 422
    assert detail['error'] == 'invalid_request'
    assert detail['valid_ids'] == [A, B]
    assert 'ghost@9' in detail['message']


def test_the_single_class_request_copies_its_choice_to_the_profile() -> None:
    payload = ExportSingleClassRequest(class_ids=[0], excluded_detectors=[A])
    assert single_routes._profile_from_request(payload).excluded_detectors == (A,)
    unset = ExportSingleClassRequest(class_ids=[0])
    assert single_routes._profile_from_request(unset).excluded_detectors is None
