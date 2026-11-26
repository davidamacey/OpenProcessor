"""The model cache plan: one host folder (OP_MODEL_CACHE_DIR) for the downloaded model files.

Chapter 6 card P4 (decision MC1). The Hugging Face hub cache, the vLLM cache and the source weights
come from the setting; the Triton model repository (built engines belong to one card) and the data
folder stay beside the install. A folder with no setting renders exactly the paths it had before.
"""

from __future__ import annotations

import pytest
import yaml

from compose._helpers import REPO_ROOT, _services
from compose.test_vlm_service_command import _interpolate


HF_TARGET = '/home/appuser/.cache/huggingface'
SERVICES_WITH_HF_CACHE = ('api-py', 'model-export', 'model-export-worker', 'segmenter')
SERVICES_WITH_WEIGHTS = ('api-py', 'model-export', 'model-export-worker')
COMPOSE_FILES = sorted(p.name for p in REPO_ROOT.glob('docker-compose*.yml'))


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
def test_the_source_weights_follow_the_setting_and_default_to_the_old_path(service: str) -> None:
    target = '/app/pytorch_models'
    assert _mount(service, target, {'OP_MODEL_CACHE_DIR': '/srv/models'}) == (
        '/srv/models/pytorch_models'
    )
    assert _mount(service, target, {}) == './pytorch_models'
    assert _mount(service, target, {'OP_MODEL_CACHE_DIR': ''}) == './pytorch_models'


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
    doc = yaml.safe_load((REPO_ROOT / name).read_text())
    for service, body in (doc.get('services') or {}).items():
        for item in (body or {}).get('volumes') or []:
            host = item.split(':')[0] if isinstance(item, str) else ''
            if host.startswith(('./cache/', './pytorch_models')):
                pytest.fail(f'{name}: {service} mounts {host} without OP_MODEL_CACHE_DIR')


def _environment(service: str, env: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in _services()[service].get('environment') or []:
        key, _, value = str(item).partition('=')
        out[key] = _interpolate(value, env)
    return out


@pytest.mark.parametrize('service', ['api-py', 'segmenter', 'vlm'])
def test_offline_models_reaches_every_service_that_calls_the_hub(service: str) -> None:
    """`--offline-models` writes HF_HUB_OFFLINE=1 to .env; the services that fetch from the hub at
    run time pass it on (huggingface_hub reads it: no network call, the cache only), default off."""
    assert _environment(service, {})['HF_HUB_OFFLINE'] == '0'
    assert _environment(service, {'HF_HUB_OFFLINE': '1'})['HF_HUB_OFFLINE'] == '1'
