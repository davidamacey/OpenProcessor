"""/live, /ready, /health endpoint behavior pins.

* ``/live`` must return 200 with ``status='alive'`` regardless of
  dependency state (kept dependency-free so liveness never flaps on
  Triton / OpenSearch degradation).
* ``/ready`` must return 200 only when *every* dep probe succeeds, and
  503 with per-service detail when at least one fails.
* ``/health`` is preserved as a backward-compat alias of ``/ready``.

The dep probes are patched out so the tests run without a live
Triton/OpenSearch stack.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


if TYPE_CHECKING:
    from types import SimpleNamespace

pytestmark = pytest.mark.integration


def _build_app() -> FastAPI:
    """Build a minimal FastAPI app that mounts ONLY the health router.

    Avoids pulling in the full src.main lifespan (Triton client pool,
    OpenSearch warm-up) which a unit-level probe test must not require.
    """
    from src.routers.health import router as health_router

    app = FastAPI()
    app.include_router(health_router)
    return app


@pytest.fixture
def app() -> FastAPI:
    return _build_app()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def _patch_probes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    triton: tuple[bool, str],
    models: tuple[bool, str, list[dict[str, str]]] = (True, 'all required models READY', []),
) -> None:
    """Replace each per-service probe with a deterministic stub."""
    from src.routers import health as health_module

    async def _stub_triton() -> tuple[bool, str]:
        return triton

    async def _stub_models() -> tuple[bool, str, list[dict[str, str]]]:
        return models

    async def _stub_dependency(name: str) -> tuple[bool, str]:
        return True, 'ok'

    monkeypatch.setattr(health_module, '_probe_dependency', _stub_dependency)
    monkeypatch.setattr(health_module, '_probe_triton', _stub_triton)
    monkeypatch.setattr(health_module, '_probe_required_models', _stub_models)


def test_live_returns_200_even_when_deps_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Liveness must NOT be coupled to dependency state."""
    _patch_probes(
        monkeypatch,
        triton=(False, 'is_server_live timeout after 2.0s'),
    )
    response = client.get('/live')
    assert response.status_code == 200
    assert response.json() == {'status': 'alive'}


def test_ready_returns_200_when_all_deps_up(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_probes(
        monkeypatch,
        triton=(True, 'is_server_live OK'),
    )
    response = client.get('/ready')
    assert response.status_code == 200
    payload = response.json()
    assert payload['status'] == 'ready'
    assert payload['services']['triton']['ok'] is True


@pytest.mark.parametrize(
    ('triton_ok', 'down_service'),
    [(False, 'triton')],
)
def test_ready_returns_503_with_detail_when_a_dep_is_down(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    triton_ok: bool,
    down_service: str,
) -> None:
    _patch_probes(
        monkeypatch,
        triton=(triton_ok, 'is_server_live OK' if triton_ok else 'ConnectError: refused'),
    )
    response = client.get('/ready')
    assert response.status_code == 503
    payload = response.json()
    assert payload['status'] == 'not_ready'
    assert payload['services'][down_service]['ok'] is False
    # Per-service detail string must carry the failure reason.
    assert payload['services'][down_service]['detail']


def test_health_is_alias_of_ready(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_probes(monkeypatch, triton=(False, 'ConnectError: refused'))
    ready = client.get('/ready')
    health = client.get('/health')
    assert health.status_code == ready.status_code == 503
    assert health.json()['services'].keys() == ready.json()['services'].keys()


class _NoCardError(RuntimeError):
    pass


class _NoDriverError(RuntimeError):
    pass


def _fake_nvml(cards: int, *, missing: type | None = None) -> SimpleNamespace:
    """The NVML calls ``visible_devices`` makes, for ``cards`` cards, or an NVML that is not there."""
    from tests.tasks.test_gpu_app_inventory import fake_nvml

    nvml = fake_nvml(tuple(f'GPU-{i}' for i in range(cards)))
    nvml.NVMLError_LibraryNotFound = _NoCardError
    nvml.NVMLError_DriverNotLoaded = _NoDriverError

    if missing is not None:

        def init() -> None:
            raise missing('no NVML')

        nvml.nvmlInit = init
    return nvml


def test_ready_carries_no_cuda_context_of_the_api_process(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API holds no CUDA context, so /ready names no per-process CUDA memory, even where torch sees a card."""
    import torch  # in requirements-test.txt: the offline tier has it, a missing one is a failure

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 0)
    _patch_probes(monkeypatch, triton=(True, 'ok'))
    resources = client.get('/ready').json()['resources']
    assert set(resources) == {'memory_mb', 'cpu_percent'}


@pytest.mark.parametrize(
    ('nvml_kwargs', 'expected'),
    [
        ({'cards': 2}, True),
        ({'cards': 0}, False),
        ({'cards': 2, 'missing': _NoCardError}, False),
        ({'cards': 2, 'missing': _NoDriverError}, False),
    ],
)
def test_root_reports_gpu_available_from_nvml(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    nvml_kwargs: dict,
    expected: bool,
) -> None:
    from src.tasks.runtime import gpu_app

    monkeypatch.setattr(gpu_app, '_import_pynvml', lambda: _fake_nvml(**nvml_kwargs))
    assert client.get('/').json()['backend']['gpu_available'] is expected


def test_the_health_router_imports_without_torch() -> None:
    """The API process runs no model: importing the router must not need torch."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        'import src.routers.health; '
        "assert 'torch' not in [m for m, v in sys.modules.items() if v is not None]"
    )
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


_PE_DOWN = [{'name': 'pe_image_encoder', 'state': 'UNAVAILABLE', 'reason': 'no model.plan'}]


@pytest.mark.parametrize('path', ['/ready', '/health'])
def test_not_ready_and_names_the_model_when_a_required_model_is_not_ready(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    _patch_probes(
        monkeypatch,
        triton=(True, 'is_server_live OK'),
        models=(False, 'not READY: pe_image_encoder', _PE_DOWN),
    )
    response = client.get(path)
    assert response.status_code == 503
    payload = response.json()
    assert payload['status'] == 'not_ready'
    assert payload['services']['triton']['ok'] is True
    assert payload['services']['models']['ok'] is False
    assert payload['services']['models']['not_ready'] == _PE_DOWN
    assert 'pe_image_encoder' in payload['services']['models']['detail']


_ACTIVE_CORE = ('pe_image_encoder', 'pe_crop_encoder')


def test_ready_counts_the_required_models_so_a_waiter_can_show_n_of_m(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`./openprocessor start` prints "models READY n of m" from `required` and `not_ready`."""
    monkeypatch.setenv('OP_REQUIRED_MODELS', 'a,b,c,d')
    _patch_probes(
        monkeypatch,
        triton=(True, 'is_server_live OK'),
        models=(False, 'not READY: a', [{'name': 'a', 'state': 'LOADING', 'reason': ''}]),
    )
    models = client.get('/ready').json()['services']['models']
    assert models['required'] == 4 + len(_ACTIVE_CORE)  # the list, plus the core encoder's engines
    assert [m['name'] for m in models['not_ready']] == ['a']


def test_ready_lists_the_models_that_only_have_to_be_loadable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With on-demand loading the body names the models the stack loads on first use, so a waiter
    does not count them as models that are still loading."""
    monkeypatch.setenv('OP_REQUIRED_MODELS', 'a,b')
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a,pe_image_encoder,pe_crop_encoder')
    _patch_probes(monkeypatch, triton=(True, 'is_server_live OK'))
    models = client.get('/ready').json()['services']['models']
    assert models['loadable'] == ['b']
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'false')
    assert client.get('/ready').json()['services']['models']['loadable'] == []


def test_live_and_root_stay_200_when_a_model_is_not_ready(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_probes(
        monkeypatch,
        triton=(True, 'ok'),
        models=(False, 'not READY: pe_image_encoder', _PE_DOWN),
    )
    assert client.get('/live').status_code == 200
    assert client.get('/').status_code == 200


def test_models_are_not_checked_when_triton_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control-plane-only installs have no Triton: the body must still show
    OpenSearch up, and carry no model verdict the installer could misread."""
    from src.routers import health as health_module

    _patch_probes(monkeypatch, triton=(False, 'ConnectError'))

    async def _boom() -> tuple[bool, str, list[dict[str, str]]]:
        raise AssertionError('models must not be probed without Triton')

    monkeypatch.setattr(health_module, '_probe_required_models', _boom)
    response = client.get('/health')
    assert response.status_code == 503
    assert 'models' not in response.json()['services']


def _stub_face_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.routers import health as health_module
    from src.services.face_privacy import FaceDataCounts

    counts = FaceDataCounts(faces=3, persons=2, named_persons=1)

    async def _stub() -> FaceDataCounts:
        return counts

    monkeypatch.setattr(health_module, '_face_data_counts', _stub)


def _triton_index_without_face_models(
    monkeypatch: pytest.MonkeyPatch,
    core_models: tuple[str, ...] = ('pe_text_encoder',),
    clip_data_type: str | None = None,
) -> None:
    from src.services.models import model_control

    names = [
        'yolov11_small_trt_end2end',
        *core_models,
        'pe_image_encoder',
        'pe_crop_encoder',
    ]

    async def _index(_self: object) -> list[dict[str, str]]:
        return [{'name': n, 'version': '1', 'state': 'READY', 'reason': ''} for n in names]

    async def _config(_self: object, name: str) -> dict[str, object]:
        image: dict[str, object] = {'name': 'images', 'dims': ['3', '224', '224']}
        if name == 'mobileclip2_s2_image_encoder' and clip_data_type:
            image['data_type'] = clip_data_type
        return {'input': [image]}

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', _index)
    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', _config)


def _patch_infra_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.routers import health as health_module

    async def _live() -> tuple[bool, str]:
        return True, 'is_server_live OK'

    async def _dependency(_name: str) -> tuple[bool, str]:
        return True, 'ok'

    monkeypatch.setattr(health_module, '_probe_dependency', _dependency)
    monkeypatch.setattr(health_module, '_probe_triton', _live)


def test_ready_ignores_face_models_and_reports_stored_data_when_faces_off(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    _patch_infra_only(monkeypatch)
    _triton_index_without_face_models(monkeypatch)
    _stub_face_counts(monkeypatch)
    response = client.get('/ready')
    assert response.status_code == 200
    faces = response.json()['services']['faces']
    assert faces['enabled'] is False
    assert faces['stored']['faces'] == 3
    assert 'faces purge' in faces['detail']


_MOBILECLIP_MODELS = ('mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder')


def test_ready_names_an_fp32_mobileclip_build_when_mobileclip_is_the_core_encoder(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import TritonModelConfig

    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    _patch_infra_only(monkeypatch)
    _stub_face_counts(monkeypatch)
    _triton_index_without_face_models(monkeypatch, _MOBILECLIP_MODELS, 'TYPE_FP32')
    response = client.get('/ready')
    assert response.status_code == 503
    detail = response.json()['services']['models']['detail']
    assert 'mobileclip2_s2_image_encoder' in detail
    assert './openprocessor models install --only mobileclip' in detail


def test_ready_accepts_a_uint8_mobileclip_build(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import TritonModelConfig

    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    _patch_infra_only(monkeypatch)
    _stub_face_counts(monkeypatch)
    _triton_index_without_face_models(monkeypatch, _MOBILECLIP_MODELS, 'TYPE_UINT8')
    _stub_face_counts(monkeypatch)
    assert client.get('/ready').status_code == 200


def test_ready_fails_when_the_switched_to_encoders_engines_are_not_in_a_written_list(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installer writes OP_REQUIRED_MODELS for the encoder chosen at install time; after a
    switch to mobileclip whose engines are not built, /ready must still say not ready."""
    from src.config.settings import TritonModelConfig

    monkeypatch.setenv('OP_REQUIRED_MODELS', 'yolov11_small_trt_end2end,pe_image_encoder')
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    _patch_infra_only(monkeypatch)
    _stub_face_counts(monkeypatch)
    _triton_index_without_face_models(monkeypatch, core_models=())
    response = client.get('/ready')
    assert response.status_code == 503
    models = response.json()['services']['models']
    assert models['ok'] is False
    assert {m['name'] for m in models['not_ready']} == set(_MOBILECLIP_MODELS)


def test_service_information_names_the_core_encoder(client: TestClient) -> None:
    models = client.get('/').json()['models']
    assert models['core_encoder'] == 'pe'
    assert models['core_image_encoder'] == 'pe_image_encoder'
    assert models['core_text_encoder'] == 'pe_text_encoder'
    assert 'clip_image' not in models
    assert 'clip_text' not in models


def test_ready_is_not_ready_when_the_repository_index_is_unreachable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.models import model_control
    from src.utils.upstream_errors import UpstreamError

    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    _patch_infra_only(monkeypatch)

    async def _down(_self: object) -> list[dict[str, str]]:
        raise UpstreamError('triton', 'triton_unavailable')

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', _down)
    response = client.get('/ready')
    assert response.status_code == 503
    assert 'repository index unreachable' in response.json()['services']['models']['detail']


def test_ready_requires_face_models_when_faces_on(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.delenv('OP_FACES_ENABLED', raising=False)
    _patch_infra_only(monkeypatch)
    _triton_index_without_face_models(monkeypatch)
    response = client.get('/ready')
    assert response.status_code == 503
    assert 'scrfd_10g_bnkps' in response.json()['services']['models']['detail']
    assert response.json()['services']['faces'] == {'enabled': True}
