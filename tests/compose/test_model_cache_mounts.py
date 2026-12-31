"""The model cache plan: one host folder (OP_MODEL_CACHE_DIR) for the downloaded model files.

Chapter 6 card P4 (decision MC1). The Hugging Face hub cache, the vLLM cache and the source weights
come from the setting; the model repository and the data folder stay beside the install. With no
setting all three are under ./cache (the weights were ./pytorch_models before 0.8.0; the installer
moves that folder once).
"""

from __future__ import annotations

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services, compose_files
from compose.test_vlm_service_command import _interpolate


HF_TARGET = '/home/appuser/.cache/huggingface'
SERVICES_WITH_HF_CACHE = ('api-py', 'model-export', 'model-export-worker')
SERVICES_WITH_WEIGHTS = ('api-py', 'model-export', 'model-export-worker')
COMPOSE_FILES = [str(p.relative_to(REPO_ROOT)) for p in compose_files()]


def _mount(service: str, target: str, env: dict[str, str]) -> str:
    """The rendered host side of the service's volume that lands on `target`."""
    hosts = []
    for item in _services()[service].get('volumes') or []:
        if not isinstance(item, str):
            continue
        host, _, rest = _interpolate(item, env).partition(':')
        if rest.split(':')[0].strip() == target:
            hosts.append(host)
    assert len(hosts) == 1, (service, target, hosts)
    return hosts[0]


@pytest.mark.parametrize('service', SERVICES_WITH_HF_CACHE)
def test_the_hub_cache_follows_the_setting(service: str) -> None:
    assert _mount(service, HF_TARGET, {'OP_MODEL_CACHE_DIR': '/srv/models'}) == (
        '/srv/models/huggingface'
    )


@pytest.mark.parametrize('service', SERVICES_WITH_HF_CACHE)
@pytest.mark.parametrize('env', [{}, {'OP_MODEL_CACHE_DIR': ''}])
def test_the_hub_cache_default_is_the_old_path(service: str, env: dict[str, str]) -> None:
    assert _mount(service, HF_TARGET, env) == './cache/huggingface'


def test_the_vllm_cache_follows_the_setting_and_defaults_to_the_old_path() -> None:
    target = '/root/.cache/huggingface'
    assert _mount('vlm', target, {'OP_MODEL_CACHE_DIR': '/srv/models'}) == '/srv/models/vllm'
    assert _mount('vlm', target, {}) == './cache/vllm'


@pytest.mark.parametrize('service', SERVICES_WITH_WEIGHTS)
def test_the_source_weights_follow_the_setting_and_default_to_the_cache_folder(
    service: str,
) -> None:
    target = '/app/pytorch_models'
    assert _mount(service, target, {'OP_MODEL_CACHE_DIR': '/srv/models'}) == (
        '/srv/models/pytorch_models'
    )
    assert _mount(service, target, {}) == './cache/pytorch_models'
    assert _mount(service, target, {'OP_MODEL_CACHE_DIR': ''}) == './cache/pytorch_models'


@pytest.mark.parametrize(
    ('service', 'target', 'host'),
    [
        ('api-py', '/app/models', './models'),
        ('api-py', '/app/data', './data'),
        ('model-export', '/app/models', './models'),
        ('model-export-worker', '/app/models', './models'),
    ],
)
def test_engines_and_data_stay_beside_the_install(service: str, target: str, host: str) -> None:
    assert _mount(service, target, {'OP_MODEL_CACHE_DIR': '/srv/models'}) == host


@pytest.mark.parametrize('name', COMPOSE_FILES)
def test_no_compose_file_names_a_cache_folder_without_the_setting(name: str) -> None:
    doc = _load_yaml(REPO_ROOT / name)
    for service, body in (doc.get('services') or {}).items():
        for item in (body or {}).get('volumes') or []:
            host = item.split(':')[0] if isinstance(item, str) else ''
            if host.startswith(('./cache/', './pytorch_models')):
                pytest.fail(f'{name}: {service} mounts {host} without OP_MODEL_CACHE_DIR')


WEIGHTS_FILES = [*COMPOSE_FILES, 'docker/test/compose.yml']
# Where the live harness's API stages an uploaded checkpoint for its export worker: the stack's own disposable
# data folder. It is not a second copy of the source weights, and a live upload must never land in the
# checkout's cache.
HARNESS_UPLOADS = '${VERIFY_DATA_DIR:-./verify-data}/pytorch_models:/app/pytorch_models'


def _weights_sources(doc: dict) -> list[str]:
    sources = []
    for body in (doc.get('services') or {}).values():
        for item in (body or {}).get('volumes') or []:
            # A short-form entry is kept whole: its ${VAR:-default} holds a colon.
            host = item.get('source', '') if isinstance(item, dict) else item
            if 'pytorch_models' in host and host != HARNESS_UPLOADS:
                sources.append(host)
    return sources


@pytest.mark.parametrize('name', WEIGHTS_FILES)
def test_every_weights_mount_uses_the_one_cache_default(name: str) -> None:
    """One default prefix, so no overlay or harness reads a second weights folder. The publisher files' own
    mount (`/app/model_sources`) may name the model store first, over the same default."""
    root = '../../cache' if name.startswith('docker/test/') else './cache'
    cache = f'${{OP_MODEL_CACHE_DIR:-{root}}}'
    for host in _weights_sources(_load_yaml(REPO_ROOT / name)):
        if ':/app/model_sources' in host:
            assert host.startswith(f'${{OP_MODEL_STORE_DIR:-{cache}}}/pytorch_models:'), (
                name,
                host,
            )
        else:
            assert host.startswith(f'{cache}/pytorch_models'), (name, host)


# --- OP_MODEL_STORE_DIR: the downloaded files from one shared folder, read only --------------

STORE_ENV = {'OP_MODEL_CACHE_DIR': '/srv/cache', 'OP_MODEL_STORE_DIR': '/srv/store'}
SOURCES_TARGET = '/app/model_sources'
EXPORT_SERVICES = ('model-export', 'engine-build', 'model-export-worker')
# Every mount of a downloaded folder: (service, container path, folder under the store).
DOWNLOADED_MOUNTS = [
    *[(service, HF_TARGET, 'huggingface') for service in SERVICES_WITH_HF_CACHE],
    ('vlm', '/root/.cache/huggingface', 'vllm'),
    ('segmenter', '/models/sam3', 'sam3'),
    *[(service, SOURCES_TARGET, 'pytorch_models') for service in EXPORT_SERVICES],
]


def _volume(service: str, target: str, env: dict[str, str]) -> list[str]:
    """``[host, target, *options]`` of the service's one short-form mount on `target`."""
    items = [
        _interpolate(item, env).split(':')
        for item in _services()[service].get('volumes') or []
        if isinstance(item, str)
    ]
    mounts = [parts for parts in items if parts[1] == target]
    assert len(mounts) == 1, (service, target, mounts)
    return mounts[0]


@pytest.mark.parametrize(('service', 'target', 'folder'), DOWNLOADED_MOUNTS)
def test_a_set_store_is_where_every_downloaded_file_is_read_from_and_read_only(
    service: str, target: str, folder: str
) -> None:
    assert _volume(service, target, STORE_ENV) == [f'/srv/store/{folder}', target, 'ro']


@pytest.mark.parametrize(('service', 'target', 'folder'), DOWNLOADED_MOUNTS)
@pytest.mark.parametrize('unset', [{}, {'OP_MODEL_STORE_DIR': ''}])
def test_without_a_store_the_downloaded_folders_stay_in_the_cache(
    service: str, target: str, folder: str, unset: dict[str, str]
) -> None:
    host = f'/srv/cache/{folder}'
    mount = _volume(service, target, {'OP_MODEL_CACHE_DIR': '/srv/cache', **unset})
    # the segmenter reads its files and has never written them
    assert mount == ([host, target, 'ro'] if service == 'segmenter' else [host, target])
    assert _volume(service, target, unset)[0] == f'./cache/{folder}'


@pytest.mark.parametrize(
    ('service', 'target', 'folder'),
    [
        # an upload is staged and stored here, and deleted with its model
        ('api-py', '/app/pytorch_models', 'pytorch_models'),
        ('model-export-worker', '/app/pytorch_models', 'pytorch_models'),
        # the video export writes its graphs and manifest under video/
        ('model-export', '/app/pytorch_models', 'pytorch_models'),
        ('engine-build', '/app/cache/engines', 'engines'),
        ('engine-build', '/app/cache/prepared', 'prepared'),
        ('engine-build', '/app/cache/tensorrt_timing', 'tensorrt_timing'),
    ],
)
def test_what_the_product_writes_stays_in_the_install_cache_and_writable(
    service: str, target: str, folder: str
) -> None:
    assert _volume(service, target, STORE_ENV) == [f'/srv/cache/{folder}', target]


def test_the_video_engine_reads_the_graphs_the_install_built() -> None:
    engines = [body for name, body in _services().items() if name.startswith('video-engine')]
    assert engines
    for engine in engines:
        [mount] = [v for v in engine['volumes'] if isinstance(v, dict)]
        assert _interpolate(mount['source'], STORE_ENV) == '/srv/cache/pytorch_models/video'


@pytest.mark.parametrize('name', COMPOSE_FILES)
def test_no_compose_file_reads_a_downloaded_folder_past_the_store(name: str) -> None:
    """An overlay that mounts the hub, vLLM or SAM 3 folder from the cache alone would undo the store."""
    for service, body in (_load_yaml(REPO_ROOT / name).get('services') or {}).items():
        for item in (body or {}).get('volumes') or []:
            if not isinstance(item, str) or 'OP_MODEL_CACHE_DIR' not in item:
                continue
            host = _interpolate(item, STORE_ENV).split(':')[0]
            if host.rsplit('/', 1)[-1] in ('huggingface', 'vllm', 'sam3'):
                assert host.startswith('/srv/store/'), f'{name}: {service} mounts {host}'


@pytest.mark.parametrize('service', EXPORT_SERVICES)
def test_the_export_services_are_told_the_store(service: str) -> None:
    assert _environment(service, {})['OP_MODEL_STORE_DIR'] == ''
    assert _environment(service, STORE_ENV)['OP_MODEL_STORE_DIR'] == '/srv/store'


HUB_SERVICES = ['api-py', 'vlm', 'model-export', 'model-export-worker']


@pytest.mark.parametrize('service', HUB_SERVICES)
def test_a_set_store_takes_the_hub_libraries_offline(service: str) -> None:
    assert _environment(service, STORE_ENV)['HF_HUB_OFFLINE'] == '1'


def _environment(service: str, env: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in _services()[service].get('environment') or []:
        key, _, value = str(item).partition('=')
        out[key] = _interpolate(value, env)
    return out


@pytest.mark.parametrize('service', HUB_SERVICES)
def test_offline_models_reaches_every_service_that_calls_the_hub(service: str) -> None:
    """`--offline-models` writes HF_HUB_OFFLINE=1 to .env; the services that fetch from the hub
    pass it on (huggingface_hub reads it: no network call, the cache only). Default off: empty,
    which the library reads as false, as it reads 0."""
    assert _environment(service, {})['HF_HUB_OFFLINE'] == ''
    assert _environment(service, {'HF_HUB_OFFLINE': '1'})['HF_HUB_OFFLINE'] == '1'
    assert _environment(service, {**STORE_ENV, 'HF_HUB_OFFLINE': '0'})['HF_HUB_OFFLINE'] == '0'
