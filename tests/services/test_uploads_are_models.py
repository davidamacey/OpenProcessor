"""An uploaded detector is a model like the built-in ones: in the same set, loaded and unloaded by the same
entry, planned beside the default detector, and its boxes carry its name and classes by name."""

from __future__ import annotations

import dataclasses
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _content_fake import offline_files
from _full_app import full_app
from clients._engine_server import Engine, Running
from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes
from fastapi.testclient import TestClient

from src.config import DetectionProfile
from src.config.settings import DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL
from src.core.db_session import get_db
from src.core.exceptions import RequestRejectedError
from src.domain import model_sets
from src.domain.region_boxes import RegionBox, boxes_write_fields, read_boxes
from src.services import engine_inference
from src.services.config_store.activation_gate import run_activation_gate
from src.services.curation import ingest_gpu_decode
from src.services.models import residency
from src.services.models.model_control import ModelControlService
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from _record_fake import Record

    from src.services.config_store.documents import ConfigAxis


#: A detector of the repository that is not the default, and one a person uploaded.
DETECTORS = pytest.mark.parametrize(
    'detector', [PREVIOUS_DETECTOR_MODEL, 'my_parts_detector'], ids=['built_in', 'uploaded']
)
IMAGE = 'pe_image_encoder'
SIZE = (640, 480)


@pytest.fixture(autouse=True)
def _fresh_ready_cache() -> Iterator[None]:
    ingest_gpu_decode._READY.clear()
    yield
    ingest_gpu_decode._READY.clear()


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, detector: str) -> Iterator[Running]:
    running = Running(Engine({detector: '', IMAGE: ''}))
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', running.url)
    yield running
    running.stop()


@DETECTORS
def test_it_is_in_the_detector_set(detector: str) -> None:
    entry = model_sets.entry_of(detector, encoder='pe')
    assert (entry.model_set, entry.stages) == ('detectors', ('detect',))


@DETECTORS
@pytest.mark.asyncio
async def test_it_loads_on_first_use_and_goes_when_another_model_needs_the_card(
    engine: Running, detector: str
) -> None:
    engine.engine.capacity = 1

    assert await residency.prepare([detector]) == [detector]
    engine.engine.last_inference[detector] = int((time.time() - 600) * 1000)
    assert await residency.prepare([IMAGE]) == [IMAGE]

    assert [name for call, name in engine.engine.calls if call == 'unload'] == [detector]


def _disabled(refused: pytest.ExceptionInfo[RequestRejectedError], detector: str) -> None:
    assert refused.value.status_code == 409
    assert (refused.value.detail['error'], refused.value.detail['model']) == (
        'model_disabled',
        detector,
    )


@DETECTORS
def test_a_detect_call_that_names_it_while_it_is_off_is_refused_and_loads_nothing(
    engine: Running, detector: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_models_off(monkeypatch, detector)
    app = full_app()

    async def no_database() -> Any:
        yield None

    monkeypatch.setitem(app.dependency_overrides, get_db, no_database)
    client = TestClient(app)
    photo = {'image': ('a.jpg', _jpeg_bytes(), 'image/jpeg')}
    batch = [('images', ('a.jpg', _jpeg_bytes(), 'image/jpeg'))]

    for url, files in (('/detect', photo), ('/detect/batch', batch)):
        response = client.post(url, params={'model_name': detector}, files=files)
        assert response.status_code == 409, response.text
        body = response.json()['detail']
        assert (body['error'], body['model']) == ('model_disabled', detector)
        assert detector in body['message']
        assert 'Models' in body['message']
    assert engine.engine.calls == []


@DETECTORS
@pytest.mark.asyncio
async def test_a_load_of_it_while_it_is_off_is_refused(
    engine: Running, detector: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_models_off(monkeypatch, detector)

    with pytest.raises(RequestRejectedError) as refused:
        await ModelControlService().load_model(detector)

    _disabled(refused, detector)
    assert engine.engine.calls == []


@DETECTORS
@pytest.mark.parametrize('axis', ['ingest_profile', 'detection_profile'])
@pytest.mark.asyncio
async def test_a_profile_that_runs_it_while_it_is_off_cannot_be_activated(
    axis: ConfigAxis, detector: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_models_off(monkeypatch, detector)
    body = (
        {'detectors': [{'model': detector}]}
        if axis == 'ingest_profile'
        else {'detector_model': detector}
    )

    with pytest.raises(RequestRejectedError) as refused:
        await run_activation_gate(axis, 'mine', None, force=True, body=body)

    _disabled(refused, detector)


def _service(tmp_path: Path, detector: str, **profile: Any) -> Any:
    """Ingest with the default detector first and ``detector`` named beside it."""
    second = DetectionProfile(
        name='secondary',
        detector_model=detector,
        detector_version='1',
        input_size=640,
        **profile,
    )
    service, _frame_engine, engine, sizes = engine_service(tmp_path, later_profiles=(second,))
    service.profile = dataclasses.replace(service.profile, detector_model=DEFAULT_DETECTOR_MODEL)
    return service, engine, sizes


@DETECTORS
def test_it_is_planned_beside_the_default_detector(tmp_path: Path, detector: str) -> None:
    service, _engine, _sizes = _service(tmp_path, detector)

    plan = ingest_gpu_decode.ingest_engine_plan(service)

    assert plan.detector is not None
    assert [plan.detector.model, *(d.model for d in plan.more_detectors)] == [
        DEFAULT_DETECTOR_MODEL,
        detector,
    ]
    assert set(engine_inference.plan_models(plan)) >= {DEFAULT_DETECTOR_MODEL, detector}


@DETECTORS
@pytest.mark.asyncio
@pytest.mark.usefixtures('offline_photos', 'export_store')
async def test_its_boxes_carry_its_name_and_their_class_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_rows: Record, detector: str
) -> None:
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    labels = tmp_path / 'second.txt'
    labels.write_text('gizmo\nthing\nwidget\n')
    service, engine, sizes = _service(tmp_path, detector, labels_path=str(labels))
    engine.detections = np.array([(16, 56, 192, 200, 0.9, 2)], np.float32)
    engine.det_source = np.array([1], np.int32)
    photo = register(sizes, _jpeg_bytes(SIZE, seed=41), SIZE)

    result = await service.ingest_batch(offline_files([photo]), ['/x/u.jpg'])

    assert result.summary.successful == 1
    [found] = record_rows.detections
    assert found['class_name'] == 'widget'
    analysers = {a: (name, version) for (_kind, name, version), a in record_rows.analysers.items()}
    assert analysers[found['analyser_id']] == (detector, '1')


@DETECTORS
def test_a_region_box_it_wrote_keeps_its_name(detector: str) -> None:
    box = RegionBox(
        box_id='b1', bbox_norm=(0.1, 0.2, 0.3, 0.4), state='accepted', detector=detector
    )

    stored = boxes_write_fields([box])

    assert [b.detector for b in read_boxes(stored)] == [detector]
