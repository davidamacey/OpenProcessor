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
    """One default prefix, so no overlay or harness reads a second weights folder."""
    root = '../../cache' if name.startswith('docker/test/') else './cache'
    for host in _weights_sources(_load_yaml(REPO_ROOT / name)):
        assert host.startswith(f'${{OP_MODEL_CACHE_DIR:-{root}}}/pytorch_models'), (name, host)


def _environment(service: str, env: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in _services()[service].get('environment') or []:
        key, _, value = str(item).partition('=')
        out[key] = _interpolate(value, env)
    return out


@pytest.mark.parametrize('service', ['api-py', 'vlm'])
def test_offline_models_reaches_every_service_that_calls_the_hub(service: str) -> None:
    """`--offline-models` writes HF_HUB_OFFLINE=1 to .env; the services that fetch from the hub at
    run time pass it on (huggingface_hub reads it: no network call, the cache only), default off."""
    assert _environment(service, {})['HF_HUB_OFFLINE'] == '0'
    assert _environment(service, {'HF_HUB_OFFLINE': '1'})['HF_HUB_OFFLINE'] == '1'
