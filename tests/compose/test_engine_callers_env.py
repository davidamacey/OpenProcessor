"""Every Python process that calls the frame engine finds it, signs in, and no service carries a retired setting.

``src/config/frame_engine.py`` reads the address from ``OP_FRAME_ENGINE_URL``. The trainer and the
export worker promote models through the engine, so they carry it beside the API and the workers. A
few workers set no address and use the default one: they make derived pictures through the engine.

The engine knows its callers by ``secrets/engine/clients.toml`` (``ensure_engine_client_files``). The
engine mounts that folder; a caller mounts the product's one secret file and nothing else of it.
Another app reaches the engine over ``engine_net``, or over the port of the opt-in overlay.

Every model runs in the engine, so no process names model families any more: a retired name in a
service's environment would make the Python processes refuse to start (``reject_retired_env``).
Docs: https://docs.docker.com/reference/compose-file/services/#volumes (long form,
``create_host_path``), https://docs.docker.com/reference/compose-file/services/#networks.
"""

from __future__ import annotations

from typing import Any

import pytest

from compose._helpers import _load_compose, _load_yaml, overlay, render
from compose._members import run_environment
from src.config.retired_env import RETIRED_ENV


BASE = 'docker-compose.yml'
HOME = 'deploy/compose/docker-compose.home.yml'
PUBLISHED = 'deploy/compose/docker-compose.engine-published.yml'

# The callers that name the engine's address.
ADDRESSED_CALLERS = (
    'api-py',
    'jobs-worker',
    'phone-ingest-worker',
    'periodic-worker',
    'open-vocab-worker',
    'media-analyse-worker',
    'curation-detection-worker',
    'curation-auto-label-worker',
    'curation-trainer',
    'model-export-worker',
    'curation-evaluator',
)
# These set no OP_FRAME_ENGINE_URL: they reach the default address for derived pictures
# (src/services/curation/derived_files.py opens the engine when a picture is not in the store).
DEFAULT_ADDRESS_CALLERS = (
    'interactive-worker',
    'library-worker',
    'library-render',
    'curation-probe-worker',
    'curation-assist-loop-worker',
)
ENGINE_CALLERS = ADDRESSED_CALLERS + DEFAULT_ADDRESS_CALLERS
# The members of the combined `api` that call the engine, with the class each signs its calls with.
HOME_MEMBER_CLASSES = {
    'api-py': 'interactive',
    'worker': 'bulk',
    'worker-fast': 'interactive',
    'curation-detection': 'bulk',
}

SECRET_TARGET = '/run/secrets/op_engine_client_secret'
ENGINE_TARGET = '/run/secrets/op_engine'
CLIENTS_FILE = f'{ENGINE_TARGET}/clients.toml'


@pytest.fixture(scope='module')
def services() -> dict[str, Any]:
    return render({}, BASE, profiles=None)


@pytest.fixture(scope='module')
def raw() -> dict[str, Any]:
    """The base file as written: ``docker compose config`` drops ``create_host_path: false``."""
    return _load_compose()['services']


def _engine_mounts(service: dict[str, Any]) -> list[dict[str, Any]]:
    """The long-form mounts whose source is under the engine's secrets folder."""
    return [
        v
        for v in service.get('volumes') or []
        if isinstance(v, dict) and '/engine' in str(v.get('source', ''))
    ]


def _assert_product_secret(service: dict[str, Any]) -> None:
    [mount] = _engine_mounts(service)
    assert mount['type'] == 'bind'
    assert mount['source'] == '${OP_SECRETS_DIR:-./secrets}/engine/clients/openprocessor'
    assert mount['target'] == SECRET_TARGET
    assert mount['read_only'] is True
    assert mount['bind'] == {'create_host_path': False}


@pytest.mark.parametrize('service', ADDRESSED_CALLERS)
def test_a_caller_carries_the_engine_address(services: dict[str, Any], service: str) -> None:
    assert services[service]['environment']['OP_FRAME_ENGINE_URL'] == 'frame-engine:8001'


def test_every_service_with_the_engine_address_is_a_listed_caller(
    services: dict[str, Any],
) -> None:
    named = {n for n, s in services.items() if 'OP_FRAME_ENGINE_URL' in s.get('environment', {})}
    assert named == set(ADDRESSED_CALLERS)


@pytest.mark.parametrize('service', ENGINE_CALLERS)
def test_a_caller_mounts_the_product_secret_and_names_it(
    services: dict[str, Any], raw: dict[str, Any], service: str
) -> None:
    _assert_product_secret(raw[service])
    env = services[service]['environment']
    assert env['OP_FRAME_ENGINE_CLIENT_SECRET_FILE'] == SECRET_TARGET
    waited_on = service in {'api-py', 'interactive-worker'}  # a person waits for its answers
    assert env['OP_FRAME_ENGINE_QUEUE_CLASS'] == ('interactive' if waited_on else 'bulk')


def test_only_the_engine_and_its_callers_mount_anything_of_the_engine_secrets(
    services: dict[str, Any], raw: dict[str, Any]
) -> None:
    mounting = {name for name, spec in raw.items() if _engine_mounts(spec)}
    assert mounting == {*ENGINE_CALLERS, 'frame-engine'}
    named = {
        name
        for name, spec in services.items()
        if 'OP_FRAME_ENGINE_CLIENT_SECRET_FILE' in spec.get('environment', {})
    }
    assert named == set(ENGINE_CALLERS)


def test_the_engine_mounts_its_folder_and_reads_the_clients_file(
    services: dict[str, Any], raw: dict[str, Any]
) -> None:
    [mount] = _engine_mounts(raw['frame-engine'])
    assert mount['type'] == 'bind'
    assert mount['source'] == '${OP_SECRETS_DIR:-./secrets}/engine'
    assert mount['target'] == ENGINE_TARGET
    assert mount['read_only'] is True
    assert mount['bind'] == {'create_host_path': False}
    assert services['frame-engine']['environment']['OP_FRAME_ENGINE_CLIENTS_FILE'] == CLIENTS_FILE


def test_only_the_engine_is_on_the_engine_network(services: dict[str, Any]) -> None:
    on_it = {name for name, spec in services.items() if 'engine_net' in spec.get('networks', {})}
    assert on_it == {'frame-engine'}
    networks = services['frame-engine']['networks']
    assert 'op_net' in networks
    assert networks['engine_net']['aliases'] == ['openprocessor-engine']


def _published_ports(service: dict[str, Any]) -> list[tuple[str, str, int]]:
    return [(p.get('host_ip', ''), p['published'], p['target']) for p in service.get('ports') or []]


def test_the_engine_port_is_not_published_by_default(services: dict[str, Any]) -> None:
    targets = {target for _, _, target in _published_ports(services['frame-engine'])}
    assert targets == {8002}, 'only the metrics'
    assert 'OP_FRAME_ENGINE_PUBLISHED_PORT' not in services['frame-engine']['environment']


def test_the_overlay_publishes_the_signed_port_on_loopback() -> None:
    engine = render({}, BASE, PUBLISHED, profiles=())['frame-engine']
    assert ('127.0.0.1', '4620', 8003) in _published_ports(engine)
    env = engine['environment']
    assert env['OP_FRAME_ENGINE_PUBLISHED_PORT'] == '8003'
    assert env['OP_FRAME_ENGINE_PUBLISHED_ON'] == '127.0.0.1'
    mounts = {v['target']: v for v in engine['volumes']}
    tls = mounts['/run/secrets/op_tls']
    assert tls['read_only'] is True
    for key in ('OP_FRAME_ENGINE_TLS_CERT_FILE', 'OP_FRAME_ENGINE_TLS_KEY_FILE'):
        assert env[key].startswith('/run/secrets/op_tls/'), key


def test_the_overlay_publishes_on_the_address_and_port_asked_for() -> None:
    asked = {'OP_ENGINE_BIND_ADDRESS': '192.0.2.7', 'OP_ENGINE_PORT': '5620'}
    engine = render(asked, BASE, PUBLISHED, profiles=())['frame-engine']
    assert ('192.0.2.7', '5620', 8003) in _published_ports(engine)
    assert engine['environment']['OP_FRAME_ENGINE_PUBLISHED_ON'] == '192.0.2.7'


def test_the_combined_app_mounts_the_product_secret() -> None:
    home = _load_yaml(overlay('home'))['services']['api']
    _assert_product_secret(home)
    env = render({}, BASE, HOME, profiles=())['api']['environment']
    assert env['OP_FRAME_ENGINE_CLIENT_SECRET_FILE'] == SECRET_TARGET


@pytest.mark.parametrize(('member', 'queue_class'), sorted(HOME_MEMBER_CLASSES.items()))
def test_a_member_of_the_combined_app_signs_with_its_class(member: str, queue_class: str) -> None:
    assert run_environment(member)['OP_FRAME_ENGINE_QUEUE_CLASS'] == queue_class


def test_no_service_carries_a_retired_setting(services: dict[str, Any]) -> None:
    carrying = {
        f'{name}: {key}'
        for name, spec in services.items()
        for key in spec.get('environment') or {}
        if key.startswith('OP_TRITON_') or key in RETIRED_ENV
    }
    assert carrying == set()
