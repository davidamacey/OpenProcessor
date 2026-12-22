"""Fixtures shared by the VLM endpoint API tests."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
import structlog
from config_store.memory_settings import revision_aware
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.services.labeling.vlm_url_policy as policy
from curation.region_profile_app import scripted_impact
from src.core import logging as app_logging
from src.core.db_session import get_db
from src.services.accounts import service_keys
from src.services.labeling.vlm_endpoint_body import VlmProbeRecord
from tests.curation.field_coverage_fakes import bind_app


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


API = '/curation'
SCOPED = f'{API}/projects/default'
GLOBAL_VLM = f'{API}/vlm/endpoints'
ACTIVE = f'{SCOPED}/vlm/endpoints'

#: Name resolution for the tests below: a compose service, a LAN box and a
#: public host. Anything else does not resolve.
DEFAULT_DNS: dict[str, list[str]] = {
    'vlm': ['172.18.0.9'],
    'gpu.lan': ['192.168.1.20'],
    'api.example.com': ['93.184.216.34'],
}


def good_probe(**over: Any) -> VlmProbeRecord:
    fields: dict[str, Any] = {
        'ok': True,
        'probed_at': '2026-09-28T12:00:00+00:00',
        'latency_ms': 12.0,
        'models_listed': ['m'],
        'model_listed': True,
        'root': 'org/real-model',
        'max_model_len': 32768,
        'vision_ok': True,
        'json_mode_supported': True,
        'reasoning_channel': False,
        'image_tokens': 260,
        'max_images_ok': True,
        'issues': [],
    }
    fields.update(over)
    return VlmProbeRecord(**fields)


@dataclass
class VlmApi:
    """The real curation app (scoped + the global router) over an in-memory
    config store, with DNS pinned and the probe scripted."""

    client: TestClient
    #: The same app, but a server error is a 500 response, not an exception.
    lenient: TestClient
    dns: dict[str, list[str]]
    probe_record: list[VlmProbeRecord] = field(default_factory=lambda: [good_probe()])
    #: The ``api_key`` each probe was given, in call order.
    probe_keys: list[str | None] = field(default_factory=list)

    def body(self, **over: Any) -> dict[str, Any]:
        return {'base_url': 'http://vlm:8000/v1', 'model': 'm', **over}

    def create(self, name: str, **body: Any) -> dict[str, Any]:
        response = self.client.post(
            GLOBAL_VLM, json={'name': name, 'body': self.body(**body), 'description': ''}
        )
        assert response.status_code == 201, response.text
        return response.json()

    def probe(self, name: str) -> dict[str, Any]:
        response = self.client.post(f'{GLOBAL_VLM}/{name}/probe')
        assert response.status_code == 200, response.text
        return response.json()

    def ready(self, name: str, **body: Any) -> dict[str, Any]:
        """Create ``name`` and record a healthy probe for it."""
        doc = self.create(name, **body)
        self.probe(name)
        return doc

    def activate(self, name: str, **payload: Any) -> Any:
        return self.client.post(f'{ACTIVE}/{name}/activate', json=payload)

    def active(self) -> dict[str, Any]:
        response = self.client.get(f'{ACTIVE}/active')
        assert response.status_code == 200, response.text
        return response.json()


@pytest.fixture
def curation_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Re-read the curation settings after a test sets an ``OP_UPLOAD_*`` limit."""
    import src.config.curation_accessors as accessors

    accessors.base_curation_config.cache_clear()
    yield
    accessors.base_curation_config.cache_clear()


@pytest.fixture
def app_logs() -> Iterator[io.StringIO]:
    """Every line the application's own logging (``configure_logging`` at DEBUG) renders while the
    test runs, botocore's included (the direct-upload tests check that no URL or key is in it)."""
    root = logging.getLogger()
    botocore = logging.getLogger('botocore')
    handlers, level, botocore_level = list(root.handlers), root.level, botocore.level
    structlog.reset_defaults()
    app_logging.configure_logging(json_logs=True, log_level='DEBUG')
    buffer = io.StringIO()
    tap = logging.StreamHandler(buffer)
    tap.setFormatter(root.handlers[0].formatter)
    root.addHandler(tap)
    yield buffer
    root.handlers[:] = handlers
    root.setLevel(level)
    botocore.setLevel(botocore_level)
    structlog.reset_defaults()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """No curation test dials out. A pinned VLM client connects to the vetted
    (fake) address instead of failing on an unresolvable name, so without this
    a stub address such as 10.0.0.7 would be a real TCP attempt: instant on a
    host that rejects it, minutes on one that drops the packets. Tests that
    exercise the connect path override this fixture."""
    import httpcore

    async def refuse(self: Any, host: str, port: int, **_kw: Any) -> Any:
        raise httpcore.ConnectError(f'no network in tests ({host}:{port})')

    monkeypatch.setattr('httpcore.AnyIOBackend.connect_tcp', refuse)


@pytest.fixture
def vlm_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> VlmApi:
    from _curation_app import API as _API
    from _signed_in import sign_in

    from src.routers.curation import vlm_catalog, vlm_endpoints
    from src.routers.curation._mounting import curation_scoped_routers, mount_curation
    from src.routers.curation._project_deps import install_project_exception_handlers
    from src.routers.curation.projects import global_router

    assert _API == API
    assert vlm_catalog  # registers /vlm/catalog and /vlm/local* on the global router
    dns = dict(DEFAULT_DNS)
    monkeypatch.setattr(policy, '_resolve', lambda host: list(dns.get(host, [])))
    monkeypatch.setattr(policy, '_docker_gateway_addresses', frozenset)
    policy.reset_policy_caches()
    monkeypatch.setenv('OP_VLM_SECRETS_DIR', str(tmp_path / 'secrets'))
    monkeypatch.delenv('OP_VLM_URL', raising=False)
    # A job started through the routes writes its state under this dir.
    import src.config.curation_accessors as curation_config_mod

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    curation_config_mod.base_curation_config.cache_clear()
    monkeypatch.delenv('OP_VLM_EXTERNAL_POLICY', raising=False)

    # A reachable frame engine with an empty repository: an unreachable one is a typed UpstreamError
    # (an outage is not an empty repository), and the vocabulary routes now let it through.
    async def empty_repository_index(_self: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(
        'src.services.models.model_control.ModelControlService.get_repository_index',
        empty_repository_index,
    )

    # The vocabulary's detector list also reads the deployment's model rows; no database here, so none.
    async def no_deployment_models() -> dict[str, str]:
        return {}

    monkeypatch.setattr(
        'src.services.models.detector_catalogue.deployment_models', no_deployment_models
    )

    # Every request of the real app begins its transactions as an actor; this bare app signs in as the
    # owner (before its routes are added) so a run that writes a job row has one.
    app = sign_in(FastAPI())
    mount_curation(
        app,
        api_prefix=API,
        global_router=global_router,
        scoped_routers=list(curation_scoped_routers()),
    )
    install_project_exception_handlers(app)
    # No database in these tests: a route that needs a session gets none and must not touch it.
    app.dependency_overrides[get_db] = lambda: None
    scripted_impact(app, monkeypatch)
    bind_app(app, monkeypatch)
    api = VlmApi(
        client=revision_aware(TestClient(app)),
        lenient=revision_aware(TestClient(app, raise_server_exceptions=False)),
        dns=dns,
    )

    async def scripted_probe(
        body: Any, *, api_key: Any, client: Any = None, is_env: bool = False
    ) -> VlmProbeRecord:
        api.probe_keys.append(api_key)
        return api.probe_record[0]

    monkeypatch.setattr(vlm_endpoints, 'probe_endpoint', scripted_probe)
    return api


@pytest.fixture
def stack(vlm_api: VlmApi, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The test-on-crop stack: the app, an item store, a fake VLM and
    a fake segmenter. See ``curation.config_test_stack``."""
    from curation.config_test_stack import build_stack

    return build_stack(vlm_api, tmp_path, monkeypatch)


def fake_photo_jpegs(unreadable: tuple[str, ...] = ()) -> Any:
    """Stands in for ``vlm_batch._photo_jpegs`` (the crops of one photo): every crop reads as a
    tiny JPEG, except for a photo whose path holds one of ``unreadable`` (its file is gone)."""

    async def fake(group: Any, _max_side: int) -> dict[str, bytes]:
        path = group[0].photo.image_path
        if any(marker in path for marker in unreadable):
            raise FileNotFoundError(path)
        return {request.key: b'jpeg' for request in group}

    return fake


@pytest.fixture
def readable_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every crop image reads as a tiny JPEG, for tests whose items have no file
    behind them but must reach the VLM (a stage whose crops are all unreadable fails)."""
    from src.services.curation import vlm_batch

    monkeypatch.setattr(vlm_batch, '_photo_jpegs', fake_photo_jpegs())


@pytest.fixture
def label_ops_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """A temp state dir for a test whose bulk label or move records an operation
    (the record is written under the bound project's ``project_state_dir``)."""
    import src.config.curation_accessors as curation_config_mod

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    curation_config_mod.base_curation_config.cache_clear()
    return tmp_path / 'state'


@pytest.fixture(autouse=True)
def _ingest_test_detector_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Names for the output indices of the fake ingest detector ``primary_end2end``
    (``ingest_fakes``): a detector that assigns classes maps its output to the registry by name,
    and the fake registries name ids 0 and 1 ``gadget`` and ``widget``. Any other model keeps
    its real label lookup."""
    from src.config import ingest_profiles

    real = ingest_profiles.get_class_names

    def names_for(model_name: str) -> dict[int, str]:
        return {0: 'gadget', 1: 'widget'} if model_name == 'primary_end2end' else real(model_name)

    monkeypatch.setattr(ingest_profiles, 'get_class_names', names_for)


@pytest.fixture
def loop_env(pg: Any, tmp_path: Any, captured_events: Any) -> Any:
    """A project in the test database for the assist loop, with blobs under ``tmp_path``."""
    from curation.assist_loop_fakes import LoopEnv

    return LoopEnv.make(pg, tmp_path)


@pytest.fixture(autouse=True)
def _no_gpu_claim_offline(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The detection worker asks the database whether a GPU claim pauses it; the offline tier has
    none, so nothing is claimed (a ``db`` test reads the real document)."""
    if request.node.get_closest_marker('db') is not None:
        return

    async def _free() -> bool:
        return False

    monkeypatch.setattr('scripts.curation.worker.state.vlm_paused', _free)


@pytest.fixture(autouse=True)
def _no_live_loop_hold_offline(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The auto-label refresh hold reads the job tables; the offline tier has none (a ``db``
    test, such as the assist-loop isolation one, runs the real check)."""
    if request.node.get_closest_marker('db') is not None:
        return
    from src.services.curation.assist_loop import service

    async def _no_loop(_session: Any) -> None:
        return None

    monkeypatch.setattr(service, 'require_no_live_loop', _no_loop)


@pytest.fixture(autouse=True)
def _default_project_has_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``default`` test record has no database behind it, so no ``lock_key``; the engine's
    derived files are named by that key (``current_project_key``). A test that binds another
    record gives it a key itself."""
    from _default_record import DEFAULT_RECORD

    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', 12)


@pytest.fixture
def derived_store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An empty local store the derived-file readers look in (``OP_STORAGE_URL``)."""
    root = tmp_path / 'store'
    root.mkdir()
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{root}')
    return root


@pytest.fixture
def derived_engine(derived_store: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The engine of a render on a miss: it writes into ``derived_store`` and records its calls."""
    from curation.derived_fakes import FakeDerivedEngine
    from src.app.resources import AppResources
    from src.services.curation import derived_files

    fake = FakeDerivedEngine(derived_store)
    monkeypatch.setattr(derived_files, 'call_engine', fake)
    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())
    return fake


@pytest.fixture(autouse=True)
def written_vectors(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The embed pass's vector writes, captured instead of sent to the database."""
    from curation.reprocess_fixtures import WrittenVectors
    from src.services.curation import reprocess_embed

    captured = WrittenVectors()
    monkeypatch.setattr(reprocess_embed, '_write_vectors', captured.write)
    return captured


@pytest.fixture(autouse=True)
def _fake_embed_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """The embed pass makes its vectors from a ``FakePE`` instead of calling a frame engine (a
    module that sends a real engine call through a fake server overrides this fixture with a
    no-op). ``set_vector_source`` names the source the edit routes embed through."""
    from curation import reprocess_fixtures as fx
    from src.services.curation import region_box_refresh, reprocess_embed, reprocess_images

    fx.set_vector_source(None)

    async def route_of(service: Any) -> Any:
        return fx.FakeEngineRoute(service.pe_encoder)

    monkeypatch.setattr(reprocess_embed, 'embed_on_gpu', fx.fake_embed_on_gpu)
    monkeypatch.setattr(reprocess_embed, 'photo_file_for_key', fx.fake_photo_file_for_key)
    monkeypatch.setattr(reprocess_images, 'gpu_embed_route', route_of)
    monkeypatch.setattr(region_box_refresh, 'app_embed_route', fx.source_route)


@pytest.fixture
def vlm_service_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The VLM worker starts only with its service key mounted: a file holding a key-shaped value
    stands in for ``/run/secrets/op_service_key``."""
    held = tmp_path / 'op_service_key'
    held.write_text(f'op_abcd1234_{"c" * 64}\n')
    monkeypatch.setattr(service_keys, 'SERVICE_KEY_FILE', held)
