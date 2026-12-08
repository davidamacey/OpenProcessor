"""D-54 / D-50: the stack renders scaled, and the beat stays one replica.

Docs: https://docs.docker.com/reference/compose-file/deploy/#replicas,
https://docs.docker.com/reference/cli/docker/compose/config/ (offline render: no build, no up).
"""

from __future__ import annotations

import shutil

import pytest

from compose._helpers import render


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')


def test_api_and_jobs_worker_render_with_two_replicas() -> None:
    services = render({'OP_API_REPLICAS': '2', 'OP_JOBS_REPLICAS': '2'})
    for name in ('api-py', 'jobs-worker'):
        assert services[name]['deploy']['replicas'] == 2, name
        assert 'container_name' not in services[name], name


def test_the_beat_is_one_replica_whatever_the_scale_variables_say() -> None:
    services = render({'OP_API_REPLICAS': '2', 'OP_JOBS_REPLICAS': '2'})
    assert services['jobs-beat']['deploy']['replicas'] == 1


def test_the_default_render_is_one_replica_of_each() -> None:
    services = render({})
    assert services['api-py']['deploy']['replicas'] == 1
    assert services['jobs-worker']['deploy']['replicas'] == 1


def test_the_scale_overlay_recreates_every_service_that_held_the_proxys_port() -> None:
    """The proxy takes VERIFY_API_PORT from the front; a front left running keeps it (port clash)."""
    from compose._helpers import REPO_ROOT, _load_yaml
    from tests.live._scale import SCALED_SERVICES

    harness = REPO_ROOT / 'docker' / 'test'
    base = _load_yaml(harness / 'compose.yml')['services']
    overlay = _load_yaml(harness / 'compose.scale.yml')['services']
    proxy_ports = {str(p).split(':')[0] for p in overlay['proxy']['ports']}
    holders = {
        name
        for name, svc in base.items()
        if proxy_ports & {str(p).split(':')[0] for p in svc.get('ports') or []}
    }
    assert 'front' in holders
    assert holders <= set(SCALED_SERVICES)
    assert 'proxy' in SCALED_SERVICES


def test_the_proxy_starts_only_after_the_service_that_gives_up_its_port() -> None:
    """Re-creating front and proxy together must not let the proxy bind the port first."""
    from compose._helpers import REPO_ROOT, _load_yaml

    overlay = _load_yaml(REPO_ROOT / 'docker' / 'test' / 'compose.scale.yml')['services']
    assert overlay['front']['ports'] == []
    assert overlay['proxy']['depends_on']['front']['condition'] == 'service_started'
    assert overlay['proxy']['depends_on']['api']['condition'] == 'service_healthy'
