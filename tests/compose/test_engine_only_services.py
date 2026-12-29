"""`--tiers engine` runs the image engine alone: deploy/compose/docker-compose.engine-only.yml.

Compose turns off a service through its profile only, so the overlay gives every other service of the main file a
profile nothing enables (https://docs.docker.com/compose/how-tos/profiles/,
https://docs.docker.com/reference/compose-file/merge/). These tests read what `docker compose config` resolves, so a
new service of the main file without a profile is red here until the overlay or the service says where it belongs.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import catalog_rows, render


BASE = 'docker-compose.yml'
DEV = 'deploy/compose/docker-compose.dev.yml'
ENGINE_ONLY = 'deploy/compose/docker-compose.engine-only.yml'
PUBLISHED = 'deploy/compose/docker-compose.engine-published.yml'

FILES = {
    'installed': (BASE, ENGINE_ONLY),
    'checkout': (BASE, DEV, ENGINE_ONLY),
    'published': (BASE, ENGINE_ONLY, PUBLISHED),
}


def _engine_only(name: str) -> dict[str, Any]:
    return render({'OP_ENGINE_BIND_ADDRESS': '127.0.0.1'}, *FILES[name], profiles=())


@pytest.mark.parametrize('name', FILES)
def test_the_engine_alone_is_exactly_two_services(name: str) -> None:
    assert sorted(_engine_only(name)) == ['frame-engine', 'volumes-init']


@pytest.mark.parametrize('name', FILES)
def test_the_engine_alone_publishes_no_port_of_the_product(name: str) -> None:
    ports = [p['target'] for s in _engine_only(name).values() for p in s.get('ports', [])]
    assert sorted(ports) == ([8002, 8003] if name == 'published' else [8002])


@pytest.mark.parametrize('name', FILES)
def test_the_segmenter_beside_the_engine_publishes_no_port(name: str) -> None:
    """`--tiers engine,segmenter`: its ports have no sign-in, and only the engine calls it."""
    env = {'OP_ENGINE_BIND_ADDRESS': '127.0.0.1'}
    services = render(env, *FILES[name], profiles=('segmenter',))
    assert sorted(services) == ['frame-engine', 'segmenter', 'volumes-init']
    assert services['segmenter'].get('ports', []) == []
    assert sorted(services['segmenter']['networks']) == ['op_net']


def test_the_engine_alone_mounts_no_secret_of_the_product() -> None:
    """The object store keys are replaced by an empty tmpfs: the tier makes no such folder, and Docker would."""
    mounts = {v['target']: v for v in _engine_only('installed')['frame-engine']['volumes']}
    assert mounts['/run/secrets/op_s3']['type'] == 'tmpfs'
    secret_sources = sorted(
        v['source'].split('/secrets/', 1)[1]
        for v in mounts.values()
        if v['type'] == 'bind' and '/secrets/' in v['source']
    )
    assert secret_sources == ['engine']


def test_the_engine_alone_keeps_both_networks() -> None:
    """`engine_net` is where other apps reach it; `op_net` is what the installer's network check requires."""
    engine = _engine_only('installed')['frame-engine']
    assert sorted(engine['networks']) == ['engine_net', 'op_net']


def test_only_the_engine_alone_takes_clips_unless_the_owner_says_otherwise() -> None:
    for files, own in (((BASE,), 'false'), ((BASE, ENGINE_ONLY), 'true')):
        for said, wanted in ({}, own), ({'OP_FRAME_ENGINE_CLIPS': '0'}, '0'):
            engine = render(said, *files, profiles=())['frame-engine']['environment']
            assert engine['OP_FRAME_ENGINE_CLIPS'] == wanted
            assert 'video' in engine['NVIDIA_DRIVER_CAPABILITIES'].split(',')


@pytest.mark.parametrize('files', [(BASE,), (BASE, ENGINE_ONLY)])
def test_the_engine_may_end_its_calls_before_docker_kills_it(files: tuple[str, ...]) -> None:
    drain = catalog_rows()['OP_FRAME_ENGINE_DRAIN_SECONDS']['default']
    ends = 10  # STOP_WAIT of engine/crates/frame_engine/src/front/vision/clips/mod.rs
    grace = render({}, *files, profiles=())['frame-engine']['stop_grace_period']
    parts = re.fullmatch(r'(?:(\d+)m)?(?:(\d+)s)?', grace)
    assert parts is not None, grace
    minutes, seconds = parts.groups()
    assert int(minutes or 0) * 60 + int(seconds or 0) > int(drain) + ends


def test_the_product_is_unchanged_without_the_overlay() -> None:
    services = render({}, BASE, profiles=())
    assert {'api', 'api-py', 'postgres', 'valkey', 'db-migrate', 'frame-engine'} <= set(services)
    mounts = {v['target']: v['type'] for v in services['frame-engine']['volumes']}
    assert mounts['/run/secrets/op_s3'] == 'bind'
