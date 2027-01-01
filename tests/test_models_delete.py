"""Found live: ``DELETE /models/{name}`` removed the TensorRT directories but
left the ONNX End2End intermediate the export had written (still listed by
the frame engine)."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import RequestRejectedError
from src.routers import models as models_router, models_lifecycle


if TYPE_CHECKING:
    from pathlib import Path


class _ModelServer:
    async def unload_model(self, _name: str) -> tuple[bool, str]:
        return True, ''


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(models_lifecycle, 'ENGINE_MODELS_DIR', tmp_path / 'models')
    monkeypatch.setattr(models_lifecycle, 'PYTORCH_MODELS_DIR', tmp_path / 'pytorch_models')
    monkeypatch.setattr(models_lifecycle, 'ModelControlService', _ModelServer)

    async def _no_other_projects() -> dict[str, frozenset[str]]:
        return {}

    monkeypatch.setattr(
        'src.services.models.model_unload_guard.ingest_models_by_project', _no_other_projects
    )

    async def _no_job(*_a: object, **_k: object) -> bool:
        return False

    monkeypatch.setattr(models_lifecycle, 'stop_active_job', _no_job)
    app = FastAPI()
    app.include_router(models_router.router)
    return TestClient(app)


def test_delete_removes_every_directory_the_export_wrote(
    client: TestClient, tmp_path: Path
) -> None:
    for name in ('m_trt_end2end', 'm_end2end', 'other_trt'):
        (tmp_path / 'models' / name).mkdir(parents=True)
        (tmp_path / 'models' / name / 'config.pbtxt').write_text('x')

    resp = client.delete(f'{models_router.router.prefix}/m')

    assert resp.status_code == 200, resp.text
    assert sorted(p.name for p in (tmp_path / 'models').iterdir()) == ['other_trt']


def _dirs(tmp_path: Path, *names: str) -> None:
    for name in names:
        (tmp_path / 'models' / name).mkdir(parents=True)
        (tmp_path / 'models' / name / 'config.pbtxt').write_text('x')


def _names(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / 'models').iterdir())


def test_delete_refuses_the_configured_detector_even_with_force(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found live: ``DELETE /models/yolov11_small`` removed the primary
    detector's files with no guard."""
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'm_trt_end2end')
    _dirs(tmp_path, 'm_trt_end2end', 'm_end2end')
    (tmp_path / 'pytorch_models').mkdir()
    (tmp_path / 'pytorch_models' / 'm.pt').write_text('w')
    for params in ({}, {'force': 'true'}):
        resp = client.delete(f'{models_router.router.prefix}/m', params=params)
        assert resp.status_code == 403, resp.text
    assert _names(tmp_path) == ['m_end2end', 'm_trt_end2end']  # nothing was removed
    assert (tmp_path / 'pytorch_models' / 'm.pt').exists()


def test_delete_of_a_core_model_needs_force(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import ServedModels

    monkeypatch.setattr(ServedModels, 'FACE_DETECT_MODEL', 'face_x_trt')
    _dirs(tmp_path, 'face_x_trt')
    refused = client.delete(f'{models_router.router.prefix}/face_x')
    assert refused.status_code == 409, refused.text
    assert _names(tmp_path) == ['face_x_trt']
    forced = client.delete(f'{models_router.router.prefix}/face_x', params={'force': 'true'})
    assert forced.status_code == 200, forced.text
    assert _names(tmp_path) == []


@pytest.mark.parametrize(
    ('listed', 'name', 'folder', 'rest'),
    [
        # the default list: a shipped model no profile protects
        ('', 'facemesh_v2', 'facemesh_v2', 'blendshape_v2'),
        ('', 'pe_image_encoder', 'pe_image_encoder', 'facemesh_v2'),
        # a detector a person put in the list, deleted by its own name and by the family's
        ('a_model, m_trt', 'm_trt', 'm_trt', 'OP_MODEL_PRELOAD=a_model in .env'),
        ('a_model,m_trt', 'm', 'm_trt', 'OP_MODEL_PRELOAD=a_model in .env'),
        ('m_trt', 'm_trt', 'm_trt', 'OP_MODEL_PRELOAD=<the models to load instead>'),
    ],
)
def test_a_model_the_engine_loads_at_start_is_not_deleted_even_with_force(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    listed: str, name: str, folder: str, rest: str,
) -> None:  # fmt: skip
    """The engine refuses to start when a model of its start list has no files."""
    monkeypatch.setenv('OP_MODEL_PRELOAD', listed)
    unload, stop = AsyncMock(return_value=(True, '')), AsyncMock(return_value=False)
    monkeypatch.setattr(_ModelServer, 'unload_model', unload)
    monkeypatch.setattr(models_lifecycle, 'stop_active_job', stop)
    _dirs(tmp_path, folder)
    (tmp_path / 'pytorch_models').mkdir()
    (tmp_path / 'pytorch_models' / f'{name}.pt').write_text('w')
    for params in ({}, {'force': 'true'}):
        resp = client.delete(f'{models_router.router.prefix}/{name}', params=params)
        assert resp.status_code == 409, resp.text
        detail = resp.json()['detail']
        assert detail['error'] == 'model_in_start_list'
        assert detail['message'].startswith(f'{folder}: ')
        assert rest in detail['message']
        assert './openprocessor start' in detail['message']
    assert _names(tmp_path) == [folder]
    assert (tmp_path / 'pytorch_models' / f'{name}.pt').exists()
    unload.assert_not_awaited()
    stop.assert_not_awaited()
    # unloading keeps the files, so it stays possible
    assert client.post(
        f'{models_router.router.prefix}/{folder}/unload', params={'force': 'true'}
    ).status_code == 200  # fmt: skip


def test_unload_refuses_a_region_protected_model_even_with_force(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found in review: ``POST /models/{name}/unload`` skipped the guard that
    ``DELETE`` applies, so the OCR models could be unloaded with one POST."""
    unload = AsyncMock(return_value=(True, ''))
    monkeypatch.setattr(_ModelServer, 'unload_model', unload)
    for name in ('paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'):
        for params in ({}, {'force': 'true'}):
            resp = client.post(f'{models_router.router.prefix}/{name}/unload', params=params)
            assert resp.status_code == 403, resp.text
    unload.assert_not_awaited()


def test_unload_of_a_core_model_needs_force(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import ServedModels

    unload = AsyncMock(return_value=(True, ''))
    monkeypatch.setattr(_ModelServer, 'unload_model', unload)
    url = f'{models_router.router.prefix}/{ServedModels.FACE_DETECT_MODEL}/unload'
    assert client.post(url).status_code == 409
    unload.assert_not_awaited()
    assert client.post(url, params={'force': 'true'}).status_code == 200
    unload.assert_awaited_once()


def _promoted(tmp_path: Path, name: str, owner: str) -> None:
    _dirs(tmp_path, name)
    import _fake_model_registry

    _fake_model_registry.current().promote(name, owner=owner)


def test_global_delete_of_a_project_promoted_model_is_a_typed_409_naming_the_owner(
    client: TestClient, tmp_path: Path
) -> None:
    """GH #86: a model /models/status lists READY (a project promote, whose name
    has no export suffix) used to 404 here. It is owned by a project, whose own
    route carries the in-use / sharing guards this one cannot, so it is refused
    with the route to use."""
    _promoted(tmp_path, 'alpha__wheels_v1', 'alpha')
    resp = client.delete(f'{models_router.router.prefix}/alpha__wheels_v1')
    assert resp.status_code == 409, resp.text
    detail = resp.json()['detail']
    assert detail['error'] == 'project_owned_model'
    assert detail['owner_project'] == 'alpha'
    assert 'alpha' in detail['message']
    assert _names(tmp_path) == ['alpha__wheels_v1']


def test_global_delete_addresses_an_exact_directory_name(
    client: TestClient, tmp_path: Path
) -> None:
    """Every name /models/status shows is addressable: the exact directory,
    not only ``{name}`` + an export suffix."""
    _dirs(tmp_path, 'm_trt_end2end', 'other_trt')
    resp = client.delete(f'{models_router.router.prefix}/m_trt_end2end')
    assert resp.status_code == 200, resp.text
    assert _names(tmp_path) == ['other_trt']


def test_global_load_resolves_the_same_names(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = AsyncMock(return_value=(True, 'ok'))
    monkeypatch.setattr(_ModelServer, 'load_model', load, raising=False)
    _promoted(tmp_path, 'alpha__wheels_v1', 'alpha')
    _dirs(tmp_path, 'm_trt')
    assert client.post(f'{models_router.router.prefix}/alpha__wheels_v1/load').status_code == 200
    assert client.post(f'{models_router.router.prefix}/m/load').json()['model_name'] == 'm_trt'


def test_a_running_export_is_stopped_before_anything_is_removed(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found in the release test: the export of a deleted model held the GPU for five more minutes, then put the
    model's folder and weights back."""
    _dirs(tmp_path, 'm', 'other')
    stopped: list[tuple[str, list[str]]] = []

    async def stop(group: str, scope: str, project: object, *, requested_by: str) -> bool:
        assert (group, project, requested_by) == ('model_export', None, 'model_delete')
        stopped.append((scope, _names(tmp_path)))
        shutil.rmtree(tmp_path / 'models' / 'm')  # the job takes back what it placed
        return True

    monkeypatch.setattr(models_lifecycle, 'stop_active_job', stop)
    resp = client.delete(f'{models_router.router.prefix}/m')

    assert resp.status_code == 200, resp.text
    assert stopped == [('m', ['m', 'other'])]
    assert 'export was stopped' in resp.json()['message']
    assert _names(tmp_path) == ['other']


def test_nothing_is_removed_while_the_export_is_still_stopping(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dirs(tmp_path, 'm')

    async def busy(*_a: object, **_k: object) -> bool:
        raise RequestRejectedError(409, {'error': 'job_busy', 'message': 'still stopping'})

    monkeypatch.setattr(models_lifecycle, 'stop_active_job', busy)
    with pytest.raises(RequestRejectedError):
        client.delete(f'{models_router.router.prefix}/m')
    assert _names(tmp_path) == ['m']
