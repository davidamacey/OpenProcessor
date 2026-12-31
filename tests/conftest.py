"""Pytest configuration for the test suite.

Some files under ``tests/`` are standalone smoke-test *scripts* meant to be
run against a live deployment (``python scripts/validation/render_visual_results.py``), not
pytest suites. They define helper functions named ``test_*(name, ...)`` that
pytest would otherwise miscollect as test cases — failing with
``fixture 'name' not found``. Exclude them from collection here; run them
directly per the project README / CLAUDE.md.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import pytest
from _default_record import DEFAULT_RECORD
from _torch_threads import keep_the_thread_cap


# Seed, world and fake modules that tests in several folders import by bare name. Their folders go on
# the path once, here, so a test file run alone imports them as the whole suite does: the 'prepend'
# import mode adds only each test file's own folder (pytest docs, "pytest import mechanisms and
# sys.path/PYTHONPATH"). tests/codegen/test_test_helper_imports.py keeps every bare import resolvable.
for _helpers in ('db', 'library', 'storage'):
    sys.path.insert(0, str(Path(__file__).resolve().parent / _helpers))


# Temporary files go to the repository's disk, not to /tmp (scripts/dev/test_temp.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'dev'))
importlib.import_module('test_temp').use_the_repository_disk(Path(__file__).resolve().parents[1])

# Read by ultralytics.utils at import: no package is pip-installed from inside a test.
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

# A git hook (the pre-push stage runs this suite) exports GIT_DIR and friends so its commands find the
# repository (githooks(5)); inherited by a test, they point every `git` call in a scratch repo at the real
# one. Drop the repository-local variables, the set `git rev-parse --local-env-vars` prints.
for _git_var in (
    'GIT_ALTERNATE_OBJECT_DIRECTORIES',
    'GIT_CONFIG',
    'GIT_CONFIG_PARAMETERS',
    'GIT_CONFIG_COUNT',
    'GIT_OBJECT_DIRECTORY',
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_IMPLICIT_WORK_TREE',
    'GIT_GRAFT_FILE',
    'GIT_INDEX_FILE',
    'GIT_NO_REPLACE_OBJECTS',
    'GIT_REPLACE_REF_BASE',
    'GIT_PREFIX',
    'GIT_SHALLOW_FILE',
    'GIT_COMMON_DIR',
):
    os.environ.pop(_git_var, None)

# The `db` tier's PostgreSQL fixtures (pg, two_sessions); inert unless a test asks for them.
pytest_plugins = [
    '_gate_plugin',
    'fixtures.postgres',
    'fixtures.seed_timeout',
    'fixtures.timeout_budgets',
    'fixtures.interrupted_queries',
    'fixtures.db_marker_policy',
    'fixtures.db_xdist_grouping',
    'fixtures.collection_gc',
    'fixtures.db_code_map',
    'fixtures.db_files',
    'fixtures.event_capture',
    'fixtures.postgres_events',
    'fixtures.job_fixtures',
    '_records_world',
    'projects.clone_state_fixture',
    'projects.photo_path_fixture',
    'curation.activation_state_fixtures',
    'curation.cross_project_leak._env',
    'curation.dataset_import.db_fixture',
    'config_store.memory_settings',
    'config_store.memory_config',
    'curation.crops_fixtures',
    'curation.auto_label_fixtures',
    'curation.region_profile_app',
]


@pytest.fixture
def socket_dir() -> Iterator[Path]:
    """A folder for a Unix socket: its path may hold 107 bytes (unix(7)), and ``tmp_path`` is longer."""
    with tempfile.TemporaryDirectory(prefix='s') as folder:
        yield Path(folder)


@pytest.fixture
def worker_app(queue_env: None) -> Any:
    """The Celery worker app with every task module imported."""
    from src.tasks.app import app

    app.loader.import_default_modules()
    return app


@pytest.fixture
def queue_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A valid queue URL and password file, so a lazily loaded Celery config can resolve."""
    password = tmp_path / 'queue_password'
    password.write_text('test-password\n')
    monkeypatch.setenv('OP_QUEUE_URL', 'redis://valkey:6379/0')
    monkeypatch.setenv('OP_QUEUE_PASSWORD_FILE', str(password))


# OP_VLM_MODEL has no hardcoded default (src/services/labeling/vlm_client.py
# DEFAULT_MODEL). A deterministic test value, set before any test module
# imports vlm_client, so the whole suite doesn't have to configure it
# per-test just to get a stable, non-empty verifier/labeler string.
os.environ.setdefault('OP_VLM_MODEL', 'test-vlm-model')

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def _control_plane_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """The startup gate finds every dependency up and the schema current.

    The lifespan refuses to start without PostgreSQL, the queue and the frame engine, and the
    Docker-free suite has none of them. A test about the gate itself replaces these two names
    again with its own probes."""
    from src.app import startup_gate

    monkeypatch.setattr(startup_gate, 'startup_probes', dict)
    monkeypatch.setattr(startup_gate, 'check_control_plane', lambda: None)


def _no_stored_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Docker-free suite has no table of per-model suppression settings: a service that reads them
    finds none (the model's own values). A `db` test reads the real table."""
    from src.services.models import suppression

    async def none(_models: object) -> dict[str, object]:
        return {}

    monkeypatch.setattr(suppression, 'stored_for', none)


@contextmanager
def _counter_watch_per_test(db: bool) -> Iterator[None]:
    """Every test starts with a fresh process snapshot of the revision counters and empty revision-keyed caches.

    A test with no database gets a watch whose read fails, so the caches under it serve nothing (the
    production behaviour while the counters cannot be read) and no test dials a database it has not got; a
    ``db`` test reads the counters of its own database."""
    import sys

    from fixtures.counters import install_watch

    from src.services.projects.counter_watch import CounterWatch

    def _clear() -> None:
        credentials = sys.modules.get('src.services.accounts.credentials')
        if credentials is not None:
            credentials._KEY_CACHE.clear()
        library_settings = sys.modules.get('src.services.library.settings')
        if library_settings is not None:
            library_settings._VALUES_CACHE.clear()
        features = sys.modules.get('src.services.curation.project_features')
        if features is not None:
            features._CACHE.clear()

    def _no_database(_names: object) -> dict[str, int]:
        msg = 'no database in an offline test'
        raise OSError(msg)

    install_watch(None if db else CounterWatch(_no_database))
    _clear()
    yield
    install_watch(None)
    _clear()


def _default_project_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test with no database reads the defaults as the features of its bound project; a ``db`` test reads its own
    database. A test that changes a feature calls ``fixtures.project_features.serve_features``."""
    from fixtures.project_features import serve_features

    serve_features(monkeypatch)


@contextmanager
def _structlog_config_restored() -> Iterator[None]:
    """A test that reconfigures structlog leaves it as it found it, down to the same processors list.

    ``configure_logging`` caches each logger on first use (``cache_logger_on_first_use``), and a cached
    logger keeps the processors list it was made with. ``capture_logs`` edits the configured list in place
    "to not break references held by bound loggers" (structlog 26.1, ``structlog/testing.py``;
    https://www.structlog.org/en/stable/testing.html), so a test that swaps the list (``configure_logging``
    again, ``reset_defaults``) leaves every logger cached before it out of reach of a later capture.
    Putting the same list object back keeps them in reach."""
    import structlog

    saved = structlog.get_config()
    yield
    structlog.configure(**saved)


@pytest.fixture(scope='session')
def _maintenance_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('maintenance')


def _maintenance_off(_maintenance_folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The install is not in maintenance: its folder exists and holds no file.

    A missing maintenance folder counts as ``offline`` (a broken mount), and the Docker-free suite
    has no state volume, so every job delivery and tick would be held. A test about the mode points
    ``state_path`` at its own file or replaces the reader again."""
    from src.utils import maintenance_state

    monkeypatch.setattr(maintenance_state, 'state_path', lambda: _maintenance_folder / 'state.json')


def _core_library_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """The API finds the built-in ``core`` library complete (``db-migrate`` makes it in the
    database, which the Docker-free suite has none of). A ``db`` test runs the real code; a test
    about the check in the lifespan or in ``/ready`` replaces this name again with its own."""
    from src.services import core_library

    async def complete() -> None:
        return None

    monkeypatch.setattr(core_library, 'core_library_problem', complete)


def _no_model_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Docker-free suite has no stored server settings: a call that names a model finds none turned off. A
    test about the switch serves its own settings (``serve_models_off``, which gives the real reader back). A
    `db` test reads the real row."""
    from src.services.models import residency

    async def none() -> frozenset[str]:
        return frozenset()

    monkeypatch.setattr(residency, 'turned_off', none)


def _models_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """The served models are all READY, so the code that waits for them (the region worker's
    start, a 503's "n of m" line) finds nothing to wait for; the Docker-free suite has no frame engine.
    A test about the wait passes its own ``read_state`` or replaces this name again; the test
    of the index read itself calls the function it captured at import."""
    from src.services.models import model_wait

    async def ready(timeout_s: float = 0.0) -> model_wait.ModelsState:
        return model_wait.ModelsState(0)

    monkeypatch.setattr(model_wait, 'read_models_state', ready)


def _front_settings_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """The start of ``api-py`` and of a ``jobs`` worker requires ``OP_PHOTO_PATH_URL`` and
    ``OP_STORAGE_URL``; the Docker-free suite sets neither (a test about the check itself calls
    the function it captured at import, ``tests/test_front_settings_at_start.py``)."""
    from src.clients import photo_path

    monkeypatch.setattr(photo_path, 'require_front_settings', lambda: None)


@pytest.fixture
def export_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local store under ``tmp_path`` and a bound ``default`` project with the key 1: exports
    and training files go to ``store/projects/1/derived/...``. Returns the store directory."""
    store = tmp_path / 'op_store'
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store}')
    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', 1)
    return store


def _reachability_valkey(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings routes read the published service reachability from Valkey; the Docker-free
    suite has none, so they read an empty one (every service ``unknown``). A test about the
    store replaces ``valkey_client`` again with its own."""
    from fixtures.fake_valkey import FakeValkey

    monkeypatch.setattr('src.services.resource_links.valkey_client', FakeValkey)


def _projects_data_root(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-project data (class registry, exports) lives under
    ``OP_PROJECTS_DATA_ROOT``; never let a test write into the repo's
    ``./data``. A test that sets its own value wins."""
    import os

    if 'OP_PROJECTS_DATA_ROOT' not in os.environ:
        monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path_factory.mktemp('projects')))


@pytest.fixture(scope='session')
def op_weights():
    """``op_weights('yolo26n.pt')`` -> cached official file; skips locally, fails in CI, when absent."""
    from _ultralytics_weights import cache_dir, verified_path

    def get(name: str) -> Path:
        path = verified_path(name)
        if path is None:
            reason = f'{name} is not in {cache_dir()} (CI job `families` provides it)'
            if os.environ.get('CI'):
                pytest.fail(reason)
            pytest.skip(reason)
        return path

    return get


@pytest.fixture
def project_export_root(export_store: Path) -> Path:
    """The bound ``default`` project's exports folder in the test store (created). Training
    routes resolve a named export only under it (``export_not_found`` otherwise), so fixture
    exports live here (``_export_refs.named_export`` writes one and answers its ref)."""
    from src.services.curation.export_support import export_path, exports_key

    root = export_path(exports_key())
    root.mkdir(parents=True, exist_ok=True)
    return root


def _in_memory_class_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every project's class registry is an in-memory stand-in unless a test installs its own
    (the real one is PostgreSQL; the offline tier has no database, the ``db`` tier does)."""
    from _class_registry_fake import InMemoryRegistries

    from src.services.classes import registry as registry_module

    monkeypatch.setattr(registry_module, '_registries', InMemoryRegistries())


@pytest.fixture(autouse=True)
def model_registry_fake(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The model registry (promotions, shares) is PostgreSQL; offline tests seed an in-memory
    one with ``model_registry_fake.promote(...)``. A ``db`` test runs the real module."""
    if request.node.get_closest_marker('db') is not None:
        return None
    import _fake_model_registry

    return _fake_model_registry.install(monkeypatch)


@pytest.fixture(autouse=True)
def embedding_registry(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every project's embedding registry is the three default spaces of a fresh project unless
    a test adds more (``embedding_registry.add(...)``); the real one is PostgreSQL, which a
    ``db`` test uses."""
    if request.node.get_closest_marker('db') is not None:
        return None
    from _embedding_registry_fake import EmbeddingRegistryFake

    return EmbeddingRegistryFake().install(monkeypatch)


@pytest.fixture(autouse=True)
def pending_calls(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> object:
    """Near-duplicate pending rows are PostgreSQL rows; the offline tier records the calls
    instead (``.calls``), and a ``db`` test writes the real rows."""
    from _pending_fake import PendingCalls

    from src.services.near_duplicates import pending

    fake = PendingCalls()
    if request.node.get_closest_marker('db') is None:
        monkeypatch.setattr(pending, 'enqueue_pending_bound', fake.enqueue_pending_bound)
    return fake


@pytest.fixture
def offline_photos(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> object:
    """Photos under a temporary folder no configured root holds (``_content_fake.OfflinePhotos``):
    ``.file(data)`` writes one and returns its :class:`PhotoFile`; the key resolves to that file and
    the front's photo calls answer from it. A test that needs a photo asks for this fixture or for
    ``photo_front``; nothing is patched for the others."""
    from _content_fake import OfflinePhotos

    offline = OfflinePhotos(lambda: tmp_path_factory.mktemp('offline-photos'))
    offline.install(monkeypatch)
    return offline


@pytest.fixture
def photo_front(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    """The Rust front's photo calls over real files (``_content_fake.PhotoFront``): the source
    root is a temporary folder (``.root``; ``.file(name, data)`` writes a photo there) and every
    caller of ``get_photo_path_client`` gets the fake."""
    from _content_fake import PhotoFront

    from src.clients import photo_path
    from src.config import curation_accessors

    root = tmp_path / 'photos'
    root.mkdir()
    monkeypatch.setenv('OP_SOURCE_ROOT', str(root))
    curation_accessors.base_curation_config.cache_clear()
    front = PhotoFront(root)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
    return front


@pytest.fixture(autouse=True)
def record_rows(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> object:
    """Ingest commits a group of photos to the record in one PostgreSQL transaction. The offline
    tier keeps that record in memory (``_record_fake.Record``: photos, items, rows, vectors, ledger,
    pending marks, events) and the serving partition places nothing; a ``db`` test writes the real
    rows."""
    from _record_fake import Record

    fake = Record()
    if request.node.get_closest_marker('db') is not None:
        return fake

    async def no_placement(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    fake.install(monkeypatch)
    monkeypatch.setattr('src.services.curation.ingest_vectors.place_new', no_placement)
    return fake


@pytest.fixture(autouse=True)
def _bind_default_project(request: pytest.FixtureRequest) -> Iterator[None]:
    """Bind the ``default`` project for every test (projects_plan.md §3.3).

    Project-scoped config raises ``ProjectNotBoundError`` when nothing is
    bound; production binds per request (route dependency) or per script
    process (``--project``). Tests that exercise binding itself, or an
    entry point that must bind on its own, opt out with
    ``@pytest.mark.unbound``."""
    from src.config.project_context import bind_process_project, bind_project

    try:
        if request.node.get_closest_marker('unbound') is not None:
            yield
        else:
            with bind_project(DEFAULT_RECORD):
                yield
    finally:
        # A script entry point run in-process binds the whole process;
        # never let that leak into the next test.
        bind_process_project(None)


@pytest.fixture(autouse=True)
def _requests_start_unbound(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every ``TestClient`` request runs in a fresh ``contextvars.Context``,
    the way uvicorn serves it: the test's own binding (above) never leaks
    into the app, so a route that forgets to bind fails here too.

    Also installs a project registry that never reaches the network: it
    knows ``default`` and nothing else. A test that needs
    more projects installs its own with ``set_project_registry``."""
    import contextvars

    from fastapi.testclient import TestClient

    from src.services.projects import registry as registry_mod

    real_request: Callable[..., object] = TestClient.request

    def _unbound_request(self: TestClient, *args: object, **kwargs: object) -> object:
        return contextvars.Context().run(real_request, self, *args, **kwargs)

    monkeypatch.setattr(TestClient, 'request', _unbound_request)

    # The lifespan (``with TestClient(app)``) starts unbound too, as it does
    # under uvicorn: its background tasks must never inherit a project.
    real_enter = TestClient.__enter__

    def _unbound_enter(self: TestClient) -> TestClient:
        return contextvars.Context().run(real_enter, self)

    monkeypatch.setattr(TestClient, '__enter__', _unbound_enter)

    class _NoDatabaseSource:
        """A registry source that never reaches a database."""

        def read_revision(self) -> NoReturn:
            raise ConnectionError('no project registry in unit tests')

        def read_all(self) -> NoReturn:
            raise ConnectionError('no project registry in unit tests')

        def read_one(self, _slug: str) -> NoReturn:
            raise ConnectionError('no project registry in unit tests')

    stub = registry_mod.ProjectRegistry(_NoDatabaseSource())
    stub._by_slug = {'default': DEFAULT_RECORD}

    # M2 made a stale registry (``.stale`` True after a failed
    # ensure_fresh) refuse every non-GET route at bind time. This stub
    # never reaches the network on purpose -- it is a deliberately frozen,
    # authoritative-for-tests snapshot, not an instance that fell behind --
    # so a real ensure_fresh() call against it would mark it stale and
    # 409 every write-route test in the suite that doesn't install its own
    # registry. Make ensure_fresh here a no-op success instead of a real
    # (failing) refresh attempt.
    async def _never_stale(self: object) -> None:
        return None

    monkeypatch.setattr(stub, 'ensure_fresh', _never_stale.__get__(stub))
    stub._refreshed = True
    registry_mod.set_project_registry(stub)

    # Script entry points resolve ``--project`` through the registry; here
    # it holds only the env-derived ``default`` (tests/projects/
    # test_script_binding.py exercises the real read).
    from src.services.projects import script_binding

    async def _default_only_registry() -> object:
        registry = registry_mod.ProjectRegistry(_NoDatabaseSource())
        registry._by_slug = {'default': DEFAULT_RECORD}
        registry._refreshed = True
        return registry

    monkeypatch.setattr(script_binding, 'load_registry', _default_only_registry)
    try:
        yield
    finally:
        registry_mod.set_project_registry(None)


@pytest.fixture(scope='session', autouse=True)
def _bind_real_keymap_functions() -> None:
    """Import the keymap router before any test patches the keymap service by dotted path.

    The router binds ``get_keymap_doc`` and ``save_keymap_doc`` with ``from ... import`` at
    import time; if the first import happened inside a patched test it would keep the fakes
    for every later test in the process."""
    import src.routers.curation.keymap  # noqa: F401 - bind the real functions first


# Module-level TTL caches (module, attribute). Production keys each by
# project, but every unit test binds the same ``default`` record, so a cache
# one test fills would answer the next test's first request.
_PROCESS_CACHES = (
    ('src.services.curation.diverse_order', '_ORDER_CACHE'),
    ('src.services.curation.clustering.outliers', '_CACHE'),
    ('src.services.curation.settings_store', '_cache'),
    ('src.routers.curation.regions_fp', '_suspected_fp_cache'),
    ('src.services.curation.eval_datasets', '_CACHE'),
    ('src.services.projects.stats', '_disk_cache'),
    # Config-store snapshots: one ConfigStore per project, keyed by
    # slug in a module-level dict -- every test binds the same ``default``
    # project, so a store one test mutates would leak into the next.
    ('src.services.config_store.store', '_STORES'),
    # The global (non-project-scoped) config store singleton (M3) -- its
    # own cache dict, never conflated with `_STORES` above.
    ('src.services.config_store.global_store', '_GLOBAL_STORE'),
    # immutable VLM endpoint revision copies fetched from the registry.
    ('src.services.config_store.vlm_snapshot', '_REVISION_CACHE'),
    ('src.services.training.preflight_scan', '_scan_cache'),
    # the labeler factory's LRU (one labeler per endpoint revision + pack).
    ('src.services.labeling.vlm_factory', '_LABELERS'),
)


def _clear_process_caches() -> None:
    import sys

    for module_name, attr in _PROCESS_CACHES:
        module = sys.modules.get(module_name)
        if module is not None:
            getattr(module, attr).clear()
    policy = sys.modules.get('src.services.labeling.vlm_url_policy')
    if policy is not None:
        policy.reset_policy_caches()


@contextmanager
def _fresh_process_caches() -> Iterator[None]:
    """No test inherits (or leaves behind) a module TTL cache."""
    _clear_process_caches()
    yield
    _clear_process_caches()


def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The VLM URL policy resolves hostnames; no test may hit real DNS (an
    unresolvable name is what the policy sees). A test that needs answers
    patches ``vlm_url_policy._resolve`` itself."""
    import src.services.labeling.vlm_url_policy as policy

    monkeypatch.setattr(policy, '_resolve', lambda _host: [])


def _detector_config_is_usable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profile validation reads a loaded detector's output names and an OCR model's input type
    from the frame engine (#362); no test reaches a real server, and a stubbed repository lists usable
    models. A test of the unusable case passes ``get_model_config`` to ``validate_profile``.
    The config carries the ``max_batch_size`` of the committed configs (32, ArcFace): the engine plan's
    batches are cut to it (``engine_inference.fit_batches``)."""
    from src.services.models.model_control import ModelControlService

    async def _config(_self: object, _model: str) -> dict[str, object]:
        return {
            'max_batch_size': 32,
            'output': [{'name': 'output0', 'dims': ['300', '6']}],
            'input': [{'name': 'x', 'data_type': 'TYPE_UINT8', 'dims': ['3', '-1', '-1']}],
        }

    monkeypatch.setattr(ModelControlService, 'get_model_config', _config)


def _ephemeral_worker_metrics_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that run ``worker.run()`` start its real /metrics HTTP server. On the
    default fixed port, two of them running at once (xdist workers, or two suites on
    one host) fail with "address already in use". Port 0 asks the OS for a free one."""
    monkeypatch.setenv('OP_REGION_WORKER_METRICS_PORT', '0')


@pytest.fixture
def vlm_env(monkeypatch: pytest.MonkeyPatch) -> str:
    """The deployment has an ``env`` built-in VLM endpoint (``OP_VLM_URL``).
    A project calls it only once it activates it (see ``vlm_env_active``).
    Returns the base URL."""
    url = 'http://vlm.invalid:8000/v1'
    monkeypatch.setenv('OP_VLM_URL', url)
    monkeypatch.setenv('OP_VLM_MODEL', 'test-vlm')
    return url


@pytest.fixture
def vlm_env_active(vlm_env: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """``vlm_env`` plus every project snapshot without an activation doc
    reading as having activated the ``env`` endpoint: a test double for a
    project that opted in, for tests whose fake storage cannot hold the
    activation doc."""
    from curation.vlm_opt_in import project_opts_in_to_env_vlm

    project_opts_in_to_env_vlm(monkeypatch)
    return vlm_env


@pytest.fixture
def reference_region_profile() -> Iterator[None]:
    """Register the example ``license_plate`` region profile
    (``examples/region_profiles/license_plate.json``) as the default.

    The neutral default has no region profile, so the detection worker's
    cascade refuses to run. Tests that exercise the cascade opt in to the
    example profile as a stored, active document of the project; the environment names
    no profile. No profile ships built in.

    The example now ships the plate detector and reads each plate with the
    reader pair; the cascade tests drive scripted doubles of one detector and
    one PP-OCR recogniser, so the fixture pins the single-reader shape these
    tests were written for (``text_reader`` both, ``text_recognizer`` ocr, no
    shipped detector) and names a detector the way a deployment that exported
    its own would, so they exercise every leg. ``parent_classes`` is emptied
    (every item in scope) because these tests drive the cascade over arbitrary
    class names. The example's own shape (detector, pair, vehicle scope) is
    pinned by ``tests/curation/test_plate_example_profile.py``.
    """
    from _region_profile_fixture import (
        REFERENCE_REGION_PROFILE,
        register_profile,
        reset_registered_profiles,
    )

    reset_registered_profiles()
    register_profile(REFERENCE_REGION_PROFILE, default=True)
    yield
    reset_registered_profiles()


@pytest.fixture
def reference_ingest_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ingest profiles named like the reference deployment: a generic
    proposer named ``coco_yolo11`` (items it leaves unlabeled carry
    ``coco_yolo11_proposal``) and a secondary classifier named
    ``classifier`` (``classifier_model``). The class_source vocabulary
    the worker and clustering code filter on is derived from these
    names."""
    monkeypatch.setenv('OP_INGEST_PRIMARY_NAME', 'coco_yolo11')
    monkeypatch.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'classifier')
    monkeypatch.setenv('OP_INGEST_SECONDARY_NAME', 'classifier')


@pytest.fixture(autouse=True)
def ingest_store_loaded(_bind_default_project: None) -> Iterator[None]:
    """The ``default`` project's config store as a worker that has already loaded it
    and found nothing active: ``project_ingest_profiles()`` resolves to the env
    profiles (it refuses on a store that never loaded or is stale). Production
    always has this because the route dependency refreshes the store; tests that
    hand a route a fake client skip that dependency. ``loaded_at`` is in the future
    so ``ensure_fresh`` does not try to read the fake. Tests of the load/refusal
    path call ``reset_config_stores()`` first."""
    from _curation_app import mark_config_store_loaded

    from src.config.project_context import try_current_project
    from src.services.config_store.store import reset_config_stores

    if try_current_project() is None:
        yield
        return
    reset_config_stores()
    mark_config_store_loaded()
    yield
    reset_config_stores()


@pytest.fixture
def no_other_projects(monkeypatch: pytest.MonkeyPatch) -> None:
    """No other project runs any ingest detector (the unload guard and the models
    list scan every project's active ingest profile)."""

    async def _none() -> dict[str, frozenset[str]]:
        return {}

    monkeypatch.setattr('src.services.models.model_unload_guard.ingest_models_by_project', _none)


@pytest.fixture
def pg_registry(pg: Any, pg_env: Any, bound_async_engine: Any, api_async_engine: Any) -> Any:
    """The real project registry on a migrated PostgreSQL, empty at the start of each test.

    Services called from the test use the engine of ``bound_async_engine`` and the app driven through
    ``TestClient`` uses the ``api_async_engine`` double; both work over the several event loops of a test.
    Test modules that use it carry ``pytest.mark.db``.
    """
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('TRUNCATE project_slugs, projects CASCADE')
    # the slug -> id cache would otherwise hand a config write the id of a truncated row
    from src.services.config_store import bound_project

    bound_project._IDS.clear()  # test-only cache reset
    # a project create writes its default spaces against the shipped encoder catalog
    from sqlalchemy.orm import Session

    from src.services.embedding_spaces.catalog import sync_catalog

    with Session(pg.engine('app')) as session:
        sync_catalog(session)
    return pg_env


def _forget_resolved_project_ids() -> None:
    """A test that makes its own ``default`` project row must not meet the id an earlier test of the
    same worker resolved for that slug (the cache is per process and the earlier row is gone)."""
    import sys

    module = sys.modules.get('src.services.config_store.bound_project')
    if module is not None:
        module._IDS.clear()  # test-only cache reset


def _stream_claims_without_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stream workers claim their projects in the database; a test with no database serves them all.

    A test marked ``db`` (``tests/workers/test_stream_claims.py``) gets the real claims.
    """
    from src.services.jobs import stream_claims

    async def select(_self: object, records: Any, *, busy: Any = ()) -> list[Any]:
        return list(records)

    async def arelease_all(_self: object) -> int:
        return 0

    monkeypatch.setattr(stream_claims.ProjectClaims, 'select', select)
    monkeypatch.setattr(stream_claims.ProjectClaims, 'arelease_all', arelease_all)


@contextmanager
def _signed_in_as_owner(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every route test runs signed in as the install owner with every scope, so the suite that calls
    routes without signing in keeps testing the route, not the sign-in. The app's ``authenticate`` is
    replaced for apps made while the test runs (``create_app``) and overridden on ``src.main.app`` when
    it was imported at collection. A test of the sign-in itself is marked ``real_auth`` and builds its
    own app with ``create_app()``."""
    import sys

    from _signed_in import as_owner

    from src.app import factory
    from src.core import auth

    monkeypatch.setattr(factory, 'authenticate', as_owner)
    main = sys.modules.get('src.main')
    # the app itself, not `main.app` read again below: a test may replace that attribute, and its
    # monkeypatch is undone only after this teardown
    app = main.app if main is not None else None
    if app is not None:
        app.dependency_overrides[auth.authenticate] = as_owner
    yield
    if app is not None:
        app.dependency_overrides.pop(auth.authenticate, None)


@pytest.fixture(scope='session', autouse=True)
def _results_shared_by_the_workers(tmp_path_factory: pytest.TempPathFactory) -> None:
    """``_run_shared.once`` builds once for all xdist workers of this run: the parent of their base temp
    directories is one folder, unique per run."""
    import _run_shared

    if 'PYTEST_XDIST_WORKER' in os.environ:
        _run_shared.share_in(tmp_path_factory.getbasetemp().parent / 'run_shared')


@pytest.fixture(scope='session', autouse=True)
def _system_actor_for_wide_fixtures() -> Iterator[None]:
    """A module- or session-scoped fixture is set up before any function-scoped one, so it would begin its
    transactions with no actor; it acts as the system too, as a script that seeds a database does. Each test
    still enters its own actor below, so a test that changes the actor cannot leak it into the next."""
    from src.db.session import system_actor

    with system_actor('test fixture'):
        yield


@contextmanager
def _system_actor_by_default() -> Iterator[None]:
    """Every test body acts as the system, as a tick or a script does: each transaction it begins binds an
    actor (chapter 13 INTERFACE section 7), so a database test needs no person. A test that proves isolation
    binds a person inside it with ``bind_user_actor``; one that proves the refusal of no actor runs its body
    in a fresh ``contextvars.Context``. Requests through ``TestClient`` start in a fresh context (above) and
    get their actor from the app, never from here."""
    from src.db import session as session_mod
    from src.db.session import system_actor

    try:
        with system_actor('test'):
            yield
    finally:
        # A script entry point run in-process binds the whole process; never let that leak.
        session_mod._PROCESS.actor = None  # test-only reset


@contextmanager
def _process_config_caches_cleared() -> Iterator[None]:
    """A test starts and ends without the per-process config caches (``functools.cache``) another test filled from its env."""
    from src.config.curation_accessors import base_curation_config
    from src.config.gpu_arbiter import get_gpu_arbiter_config

    base_curation_config.cache_clear()
    get_gpu_arbiter_config.cache_clear()
    yield
    base_curation_config.cache_clear()
    get_gpu_arbiter_config.cache_clear()


@pytest.fixture(autouse=True)
def _clean_process(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    _maintenance_folder: Path,
) -> Iterator[None]:
    """The process state every test starts from: the helpers above, entered in one fixture.

    One fixture, not one per helper: pytest resolves every autouse fixture for every test function while it
    collects (https://docs.pytest.org/en/stable/reference/fixtures.html, "Autouse fixtures are executed first
    within their scope"), and each xdist worker collects the whole suite, so 22 of them were a large part of
    a worker's collection time. A state a test asks for by name, or replaces, stays a fixture of its own."""
    db = request.node.get_closest_marker('db') is not None
    _control_plane_ready(monkeypatch)
    _detector_config_is_usable(monkeypatch)
    _ephemeral_worker_metrics_port(monkeypatch)
    _forget_resolved_project_ids()
    _front_settings_ready(monkeypatch)
    _in_memory_class_registries(monkeypatch)
    _maintenance_off(_maintenance_folder, monkeypatch)
    _models_ready(monkeypatch)
    _no_real_dns(monkeypatch)
    _projects_data_root(tmp_path_factory, monkeypatch)
    _reachability_valkey(monkeypatch)
    keep_the_thread_cap(monkeypatch)
    if not db:
        _core_library_ready(monkeypatch)
        _default_project_features(monkeypatch)
        _no_model_turned_off(monkeypatch)
        _no_stored_suppression(monkeypatch)
        _stream_claims_without_database(monkeypatch)
    with ExitStack() as states:
        states.enter_context(_counter_watch_per_test(db))
        states.enter_context(_fresh_process_caches())
        states.enter_context(_process_config_caches_cleared())
        if request.node.get_closest_marker('real_auth') is None:
            states.enter_context(_signed_in_as_owner(monkeypatch))
        states.enter_context(_structlog_config_restored())
        states.enter_context(_system_actor_by_default())
        yield


@pytest.fixture
def outbound_covers_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The burn pipeline's own tests: turn on the switch that parks covering of what leaves the account
    (``OUTBOUND_COVERS_ENABLED``, owner decision 13 Dec 2026)."""
    from src.domain import redaction

    monkeypatch.setattr(redaction, 'OUTBOUND_COVERS_ENABLED', True)
