"""The three-project environment (app, records, fake transport) the isolation tests share."""

from __future__ import annotations

import subprocess  # nosec B404 - only patched to refuse, never called
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pytest
from _class_registry_fake import registry_of
from _content_fake import PhotoFront
from integration.ingest_fakes import FakePEEncoder, FakeTritonPool
from opensearchpy import AsyncOpenSearch

from curation import _ingest_profile_world as ingest_profile_world
from curation.cross_project_leak._constants import CLASS_NAMES, EMBED_DIM
from curation.cross_project_leak._pg_rows import seed_pg_rows
from curation.cross_project_leak._pg_world import seed_world_files
from curation.cross_project_leak._seeded_files import _docs, _seed_files, _vec
from curation.cross_project_leak._seeders import _seed_vlm
from curation.cross_project_leak._transport import (
    _FAKE_VLM_HOST,
    LeakEnv,
    _fake_vlm_reply,
    _FakeTransport,
    _RecordingTransport,
)
from curation.derived_fakes import FakeDerivedEngine
from curation.engine_fakes import Engine
from src.clients import photo_path
from src.config.settings import TritonModelConfig
from src.services.curation import derived_files, semantic_search_image


if TYPE_CHECKING:
    from pathlib import Path


async def _create_active(slug: str) -> None:
    """One project row, ``active`` the way a finished create leaves it (no indexes to build), with
    the default spaces a real create writes and their vector tables, so ingest does not refuse the
    project as ``project_predates_record``."""
    from src.services.projects.lifecycle import create_vector_tables
    from src.services.projects.records import new_project_for, record_from_row
    from src.services.projects.store import create_with_default_spaces, run_repo

    row = await run_repo(
        'seed the leak environment',
        create_with_default_spaces,
        new_project_for(slug, display_name=slug.title(), status='active'),
    )
    await create_vector_tables(record_from_row(row))


class _LeakPEEncoder(FakePEEncoder):
    """The ingest fake, at the seed data's embedding width (so the
    clustering and scoring routes see one consistent pool)."""

    async def embed_crops(self, crops: list[np.ndarray], max_batch: int = 32) -> np.ndarray:
        return np.array([_vec(100 + i) for i in range(len(crops))], dtype=np.float32)

    text_model = TritonModelConfig.PE_TEXT_MODEL

    def ensure_text_ready(self) -> bool:
        return True

    def encode_text(self, queries: list[str]) -> np.ndarray:
        return np.array([_vec(300 + i) for i in range(len(queries))], dtype=np.float32)

    async def embed_whole_frame_image(self, img: Any) -> np.ndarray:
        self.whole_frame_sizes.append(img.size)
        return np.array(_vec(200), dtype=np.float32)


@pytest.fixture
def leak_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reference_region_profile: None,
    pg_registry: Any,
    pg: Any,
    captured_events: list[dict[str, Any]],
) -> Any:
    """The real app, three seeded projects, a recording layer above the
    real guard, and no way out of the process (no network, no subprocess)."""
    from cachetools import TTLCache
    from fixtures.job_fixtures import FakeProducer

    import src.config.curation_accessors as curation_config_mod
    from src.clients import task_queue
    from src.config.curation_roles import IndexRole
    from src.core.dependencies import app_state, get_async_triton
    from src.services.curation import index_bootstrap, settings_store
    from src.services.projects import guard, registry as registry_mod
    from src.services.projects.registry import ProjectRegistry

    for name, sub in {
        'STATE_DIR': 'state',
        'AUTO_LABEL_STATE_DIR': 'jobs/auto_label',
        'BAKEOFF_JOBS_DIR': 'state/bakeoff_jobs',
        'PROJECTS_DATA_ROOT': 'projects',
        'PROBE_JOBS_DIR': 'jobs/probe',
        'SELECT_JOBS_DIR': 'jobs/select',
        'SCORES_STATE_DIR': 'jobs/scores',
        'VIZ_JOBS_DIR': 'jobs/viz',
        'REGION_DRAIN_STATE_DIR': 'jobs/region_drain',
        'HEARTBEAT_DIR': 'state/heartbeats',
        'TRAIN_RUNS_ROOT': 'state/training_runs',
        'SOURCE_ROOT': 'images',
        'TRITON_MODEL_REPO': 'models',
    }.items():
        monkeypatch.setenv(f'OP_{name}', str(tmp_path / sub))
    monkeypatch.setenv('OP_S3_ALLOWED', 'sweep-allowed-bucket')
    # Before the project records are built: a record with a key keeps its exports in the store
    # (``projects/<key>/derived/exports``), and the registry rebuilds each record from the setting.
    store_root = tmp_path / 'store'
    store_root.mkdir()
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store_root}')
    # A route that queues a job (class merge, upload, dataset import) sends its message to a
    # recorder and wakes nobody: there is no broker or Valkey in the sweep.
    fake_producer = FakeProducer()
    monkeypatch.setattr(task_queue, 'producer_app', lambda: fake_producer)
    monkeypatch.setattr(task_queue, 'mark_queued', lambda *_a, **_k: None)
    monkeypatch.setattr(task_queue, 'clear_queued', lambda *_a, **_k: None)
    monkeypatch.setattr('src.services.jobs.service.wake', lambda *_a, **_k: None)
    # The preflight asks the broker which workers consume gpu_train; the sweep has none.
    monkeypatch.setattr('src.services.training.trainer_reachability._inspect_active_queues', dict)
    # `ensure_fresh` skips the config read while the snapshot is under a
    # second old, so how many `configs` operations a route issues would
    # depend on how fast the previous route ran, and the sweep compares
    # those counts between projects. Pin the window to zero: every route
    # reads, for every project, in every run.
    from src.services.config_store.store import ConfigStore

    real_ensure_fresh = ConfigStore.ensure_fresh

    async def ensure_fresh_always(self: Any, max_age_s: float = 1.0) -> Any:
        return await real_ensure_fresh(self, max_age_s=0.0)

    monkeypatch.setattr(ConfigStore, 'ensure_fresh', ensure_fresh_always)
    for flag in ('SCORES_ENABLED', 'SELECT_DIVERSE_ENABLED', 'VIZ_PROJECTION_ENABLED'):
        monkeypatch.setenv(f'OP_{flag}', '1')
    # Diverse selection over the job path (the one that writes); the
    # inline path answers from memory.
    monkeypatch.setenv('OP_SELECT_SYNC_MAX_OPS', '1')
    monkeypatch.setenv('OP_REGION_FIELD_EMBEDDING', 'pe_embedding')
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'fake_item_detector')
    # The seed-from-detector route reads the detector's label list.
    # It must live inside the model repository (OP_TRITON_MODEL_REPO above).
    # Not the model's own directory: that lookup is cached across tests.
    labels = tmp_path / 'models' / '_sweep_labels' / 'detector_labels.txt'
    labels.parent.mkdir(parents=True, exist_ok=True)
    labels.write_text('seed probe\n')
    monkeypatch.setenv('OP_INGEST_PRIMARY_LABELS_PATH', str(labels))
    # so a segmenter-only region-profile body (_region_profile_body())
    # never trips no_candidate_source in the sweep -- the segmenter health
    # probe itself still fails closed (network is disabled here), which is
    # exactly the segmenter_unreachable warning/activation-error path
    # those routes' bodies exercise (force=true on activate bypasses it).
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter-disabled-in-leak-test:8000')
    monkeypatch.setattr(curation_config_mod, '_default_curation_config', None)
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', set())
    # Keyed by index (audited), but its 5 s TTL would let wall-clock time
    # change which index roles a route reaches between the two passes: a frozen
    # clock keeps every entry fresh.
    monkeypatch.setattr(settings_store, '_cache', TTLCache(maxsize=64, ttl=5.0, timer=lambda: 0.0))
    # A UMAP fit the fixture's small pool supports (the defaults need
    # more points than the fixture seeds).
    from src.services.curation.clustering import pool_size

    monkeypatch.setattr(pool_size, 'UMAP_N_COMPONENTS', 2)
    monkeypatch.setattr(pool_size, 'UMAP_N_NEIGHBORS', 3)
    # The auto-label module resolves its state dir per bound project
    # (``_state_dir()`` -> ``get_curation_config().autolabel_dir``, itself
    # ``OP_AUTO_LABEL_STATE_DIR`` + ``/projects/<slug>``) -- keep it inside
    # tmp_path so the sweep never touches the host's /jobs. Must be set
    # before the project records below are built from this env.
    al_dir = tmp_path / 'jobs' / 'auto_label'
    monkeypatch.setenv('OP_AUTO_LABEL_STATE_DIR', str(al_dir))
    # The (P2-owned) auto-label module resolves its state dir fresh per
    # bound project on every call (`_state_dir()` -> the bound project's
    # own `autolabel_dir`, a PROJECT_SCOPED_FIELDS entry) -- there is no
    # import-time module constant left to patch. Redirect the env var
    # `resources_for_new` reads instead, so the sweep never touches the
    # host's /jobs and each project's own nested dir
    # (`<this>/projects/<slug>`, `default` included per P1R §6.1/D-A) is
    # kept inside tmp_path.
    monkeypatch.setenv('OP_AUTO_LABEL_STATE_DIR', str(tmp_path / 'jobs' / 'auto_label'))

    import asyncio

    from src.services.projects.bootstrap import bootstrap_default_project

    registry = ProjectRegistry()

    async def _seed_projects() -> None:
        await bootstrap_default_project()
        for slug in ('alpha', 'beta'):
            await _create_active(slug)
        await registry.refresh_strict()

    records = {}
    asyncio.run(_seed_projects())
    records = dict(registry.snapshot())

    store: dict[str, dict[str, dict[str, Any]]] = {}
    for slug, record in records.items():
        for role_value, docs in _docs(slug).items():
            store[record.resources.indexes[IndexRole(role_value)]] = docs
    for slug, record in records.items():
        registry_of(record).seed_rows(
            [
                {'class_id': 1, 'class_name': CLASS_NAMES[slug]},
                {'class_id': 2, 'class_name': f'{slug}_second'},
            ]
        )
    own_dirs = {slug: _seed_files(record, tmp_path) for slug, record in records.items()}

    registry_mod.set_project_registry(registry)

    accesses: list[tuple[str | None, str, str, str]] = []
    fake = _FakeTransport(store)
    raw = AsyncOpenSearch(hosts=['http://127.0.0.1:9'])
    raw.transport = fake
    guard.install_project_guard(raw, registry)
    raw.transport = _RecordingTransport(raw.transport, accesses)

    from src.clients.opensearch.client import OpenSearchClient

    wrapper = OpenSearchClient(hosts=['http://127.0.0.1:9'])
    wrapper.client = raw
    monkeypatch.setattr(app_state, '_opensearch_client', wrapper)

    env = LeakEnv(
        app=None,
        records=records,
        accesses=accesses,
        transport=fake,
        own_dirs=own_dirs,
        root=tmp_path,
    )
    for slug in records:
        _seed_vlm(env, slug)
    env.events = captured_events
    env.pg_ids = seed_pg_rows(pg, records, tmp_path)
    env.pg_conninfo = pg.conninfo('super')
    for slug, record in records.items():
        seed_world_files(
            record, env.pg_ids[slug]['train_job_id'], tmp_path, env.pg_ids[slug]['loop_id']
        )

    def _no_network(*_a: Any, **_k: Any) -> Any:
        raise httpx.ConnectError('network disabled in the leak test')

    async def _only_the_fake_vlm(_self: Any, request: httpx.Request) -> httpx.Response:
        if request.url.host == _FAKE_VLM_HOST:
            return _fake_vlm_reply(request)
        return _no_network()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', _only_the_fake_vlm)
    monkeypatch.setattr(
        'src.services.labeling.vlm_pinning.PinnedTransport.handle_async_request', _only_the_fake_vlm
    )
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', _no_network)
    # Every VLM route talks to the in-process fake VLM (a real
    # OpenAI-shaped reply), so the labeling/verify routes really write.
    # Every VLM route talks to the in-process fake VLM (a real
    # OpenAI-shaped reply) through the ``env`` built-in endpoint, so the
    # labeling/verify routes really write.
    from src.services.labeling import vlm_url_policy

    monkeypatch.setattr(
        vlm_url_policy, '_resolve', lambda host: ['10.20.30.40'] if host == _FAKE_VLM_HOST else []
    )
    monkeypatch.setenv('OP_VLM_URL', f'http://{_FAKE_VLM_HOST}/v1')
    monkeypatch.setenv('OP_VLM_MODEL', 'leak-test-vlm')

    def _no_subprocess(*_a: Any, **_k: Any) -> Any:
        raise OSError('subprocesses disabled in the leak test')

    monkeypatch.setattr(subprocess, 'Popen', _no_subprocess)
    monkeypatch.setattr(subprocess, 'run', _no_subprocess)

    import asyncio

    async def _no_exec(*_a: Any, **_k: Any) -> Any:
        raise OSError('subprocesses disabled in the leak test')

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', _no_exec)
    monkeypatch.setattr(asyncio, 'create_subprocess_shell', _no_exec)

    class _DeadTriton:
        async def is_server_live(self) -> bool:
            return False

        def __getattr__(self, name: str) -> Any:
            raise ConnectionError(f'triton disabled in the leak test ({name})')

    import src.app.resources as resources_module
    from src.main import app

    env.app = app
    app.dependency_overrides[get_async_triton] = lambda: (
        _DeadTriton()
    )  # FastAPI parses a class here as a dependency with parameters

    # Ingest runs end to end: a fake detector pool and PE encoder at the
    # service boundary (the same fakes the ingest integration tests use).
    class _LeakTritonPool(FakeTritonPool):
        # The engine stage asks Triton whether the detector and PE encoder are loaded; an
        # ingest-profile activation asks the same, and the sweep's `force` skips it.
        async def is_model_ready(self, _name: str) -> bool:
            return True

        async def probe_model_ready(self, _name: str, **_kw: Any) -> bool:
            return True

        async def get_model_output_names(self, _name: str) -> list[str]:
            return ingest_profile_world.FUSED

        async def get_model_output_shape(self, _name: str, _output: str) -> tuple[int, ...]:
            return (-1, 300, 6)

    monkeypatch.setattr(resources_module, 'get_async_triton_pool', _LeakTritonPool)
    # Every photo goes through the frame engine (a request it cannot take is 503 engine_unavailable,
    # so the ingest routes would never run): the fake engine answers each real file, and the detector
    # and PE encoder read as loaded.
    engine = Engine('ok', {})
    engine.read_sizes = True
    engine.embed_dim = (
        EMBED_DIM  # the seeded vectors' width, or the umap rebuild reads a mixed page
    )
    monkeypatch.setattr(resources_module, 'get_frame_engine_pool', lambda: engine)
    # The route names a photo by its key and asks the front (fingerprint, capture): the fake front
    # answers from the seeded files under the source root.
    front = PhotoFront(tmp_path / 'images')
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
    # search-by-picture imported the getter by name, so it needs the fake too
    monkeypatch.setattr(semantic_search_image, 'get_photo_path_client', lambda: front)
    # A picture route that misses asks the engine to write the file once: the fake engine writes
    # it into a local store, where the reader looks (the store the front would serve).
    monkeypatch.setattr(derived_files, 'call_engine', FakeDerivedEngine(store_root))

    # The repository index is the server's own list of models; with no server the control
    # service fails closed (503 triton_unavailable), so the sweep serves an empty repository.
    async def _empty_repository(_self: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(
        'src.services.models.triton_control.TritonControlService.get_repository_index',
        _empty_repository,
    )
    had_encoder = hasattr(app.state, 'pe_encoder')
    previous_encoder = getattr(app.state, 'pe_encoder', None)
    app.state.pe_encoder = _LeakPEEncoder()
    try:
        yield env
    finally:
        app.dependency_overrides.pop(get_async_triton, None)
        registry_mod.set_project_registry(None)
        if had_encoder:
            app.state.pe_encoder = previous_encoder
        else:
            del app.state.pe_encoder
