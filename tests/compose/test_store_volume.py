"""The upload store: one volume, read-write in the front, the engine and the Python services that write
into it (the API, the trainer and the two media workers), read-only in every other Python service,
with the landing folder inside it (INTERFACE.md sections 2 and 10, lane C1; section 15.4 for the
media workers).

These tests parse the compose files and the two Dockerfiles; no Docker runs.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_compose, _load_yaml, _services


STORE_VOLUME = 'openprocessor-store'
STORE_URL = 'file:///data/store'
# Every service that mounts the state volume reads the store, read-only.
PYTHON_SERVICES = (
    'api-py',
    'jobs-worker',
    'interactive-worker',
    'periodic-worker',
    'open-vocab-worker',
    'cluster-worker',
    'library-worker',
    'media-remux-worker',
    'media-transcode-worker',
    'library-render',
    'curation-detection-worker',
    'curation-vlm-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
    'curation-evaluator',
    'curation-trainer',
)
# The services that write exports (api-py) or training run files (api-py: the snapshot; the trainer)
# and the prepared video versions (kind `video`) of the two media workers.
STORE_WRITERS = ('api-py', 'curation-trainer', 'media-remux-worker', 'media-transcode-worker')
HARNESS = REPO_ROOT / 'docker' / 'test' / 'compose.yml'


def mounts(service: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The service's volumes by container path, short and long syntax alike."""
    found: dict[str, dict[str, Any]] = {}
    for entry in service.get('volumes') or []:
        if isinstance(entry, dict):
            found[entry['target']] = {
                'source': entry['source'],
                'read_only': bool(entry.get('read_only')),
                'subpath': (entry.get('volume') or {}).get('subpath'),
            }
            continue
        parts = re.sub(r'\$\{[^}]*\}', 'VAR', str(entry)).split(':')
        mode = parts[2] if len(parts) > 2 else ''
        found[parts[1]] = {'source': parts[0], 'read_only': mode == 'ro', 'subpath': None}
    return found


def env(service: dict[str, Any]) -> dict[str, str]:
    raw = service.get('environment') or []
    if isinstance(raw, dict):
        return {k: str(v) for k, v in raw.items()}
    return dict(e.split('=', 1) for e in raw if '=' in e)


def test_the_store_is_a_named_volume() -> None:
    assert STORE_VOLUME in _load_compose()['volumes']


def test_the_state_volume_mounters_are_exactly_the_python_services() -> None:
    # volumes-init, the one-shot that populates the volume, is tested in test_first_mount_race.py
    mounting = {
        name
        for name, svc in _services().items()
        if name != 'volumes-init'
        and '/var/lib/openprocessor' in mounts(svc)
        and mounts(svc)['/var/lib/openprocessor']['source'] == 'openprocessor-state'
    }
    assert mounting == set(PYTHON_SERVICES)


@pytest.mark.parametrize('name', ['api', 'frame-engine'])
def test_the_front_and_the_engine_write_the_store(name: str) -> None:
    mount = mounts(_services()[name])['/data/store']
    assert mount == {'source': STORE_VOLUME, 'read_only': False, 'subpath': None}


@pytest.mark.parametrize('name', [n for n in PYTHON_SERVICES if n not in STORE_WRITERS])
def test_python_reads_the_store_and_never_writes_it(name: str) -> None:
    mount = mounts(_services()[name])['/data/store']
    assert mount == {'source': STORE_VOLUME, 'read_only': True, 'subpath': None}


@pytest.mark.parametrize('name', STORE_WRITERS)
def test_the_services_that_write_into_the_store_mount_it_read_write(
    name: str,
) -> None:
    mount = mounts(_services()[name])['/data/store']
    assert mount == {'source': STORE_VOLUME, 'read_only': False, 'subpath': None}


@pytest.mark.parametrize('name', ['api', 'frame-engine', *PYTHON_SERVICES])
def test_every_store_user_names_the_store_url(name: str) -> None:
    assert env(_services()[name])['OP_STORAGE_URL'] == STORE_URL


def test_no_separate_landing_volume() -> None:
    text = ''.join(p.read_text() for p in REPO_ROOT.glob('docker-compose*.yml'))
    text += ''.join(p.read_text() for p in (REPO_ROOT / 'docker').rglob('compose*.yml'))
    assert 'openprocessor-landing' not in text


def test_the_landing_folder_is_inside_the_store() -> None:
    services = _services()
    assert env(services['api'])['OP_LANDING_ROOT'] == '/data/store/landing'
    assert env(services['frame-engine'])['OP_FRAME_ENGINE_LANDING_ROOT'] == '/data/store/landing'


def test_the_harness_wires_the_store_the_same_way_under_verify_data() -> None:
    services = _load_yaml(HARNESS)['services']
    process_env = _load_yaml(HARNESS)['x-process-env']
    assert process_env['OP_STORAGE_URL'] == 'file:///verify-data/store'
    for name in ('front', 'frame-engine'):
        assert env(services[name])['OP_STORAGE_URL'] == 'file:///verify-data/store'
        mount = mounts(services[name])['/verify-data/store']
        assert mount['source'].endswith('/store')
        assert not mount['read_only']
    assert env(services['front'])['OP_LANDING_ROOT'] == '/verify-data/store/landing'
    assert (
        env(services['frame-engine'])['OP_FRAME_ENGINE_LANDING_ROOT']
        == '/verify-data/store/landing'
    )


@pytest.mark.parametrize(
    ('dockerfile', 'user'),
    [('docker/op-server/Dockerfile', 'opserver'), ('docker/frame-engine/Dockerfile', 'engine')],
)
def test_the_image_makes_the_store_folder_and_owns_it_before_the_user_line(
    dockerfile: str, user: str
) -> None:
    lines = (REPO_ROOT / dockerfile).read_text().splitlines()
    run = f'RUN mkdir -p /data/store/landing && chown -R {user}:{user} /data/store'
    user_line = f'USER {user}'
    assert run in lines
    assert user_line in lines
    assert lines.index(run) < lines.index(user_line)
    assert re.fullmatch(r'USER \w+', next(ln for ln in lines if ln.startswith('USER ')))


def test_the_api_image_owns_the_store_and_the_projects_folder_for_a_first_mount() -> None:
    """Whichever container mounts an empty named volume first, Docker copies the image folder's
    contents into it, so the root Dockerfile (the api image) makes both folders, owned by appuser
    (uid 1000, as the front's and the engine's users), in its base stage."""
    text = (REPO_ROOT / 'Dockerfile').read_text()
    base = text[text.index('AS base') : text.index('AS builder\n')]
    assert 'mkdir -p /var/lib/openprocessor/projects /data/store/landing' in base
    assert 'chown -R appuser:appuser /var/lib/openprocessor /data/store' in base


def test_the_engine_starts_after_python_has_populated_the_state_volume() -> None:
    depends = _services()['frame-engine']['depends_on']
    assert depends['api-py'] == {'condition': 'service_started'}
    assert depends['triton-server'] == {'condition': 'service_started'}
