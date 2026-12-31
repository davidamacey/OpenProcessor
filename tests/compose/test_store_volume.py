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

from compose._helpers import REPO_ROOT, _load_compose, _load_yaml, _services, compose_files


STORE_VOLUME = 'openprocessor-store'
STORE_URL = '${OP_STORAGE_URL:-file:///data/store}'
# Every service that mounts the state volume reads the store, read-only.
PYTHON_SERVICES = (
    'api-py',
    'jobs-worker',
    'interactive-worker',
    'periodic-worker',
    'backup-worker',
    'open-vocab-worker',
    'cluster-worker',
    'library-worker',
    'library-scan-worker',
    'phone-ingest-worker',
    'media-remux-worker',
    'media-transcode-worker',
    'media-analyse-worker',
    'library-render',
    'curation-detection-worker',
    'curation-vlm-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
    'curation-probe-worker',
    'curation-evaluator',
    'curation-trainer',
)
# The services that write exports (api-py) or training run files (api-py: the snapshot; the trainer)
# and the prepared video versions (kind `video`) of the two media workers (the analysis worker keeps the stills
# of a video's faces and poster under the same kind), and the files a restore puts back
# (`restic restore --overwrite never`, only keys the store lacks) by the backup worker, the export folders a
# project delete removes by the jobs worker, and the library worker's
# exports (the zip and the print export write them, the print sweep deletes them;
# tests/compose/test_store_write_policy.py derives the writing job kinds from the code).
STORE_WRITERS = (
    'api-py',
    'jobs-worker',
    'curation-trainer',
    'media-remux-worker',
    'media-transcode-worker',
    'backup-worker',
    'media-analyse-worker',
    'library-worker',
    'library-scan-worker',
)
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
    # The video engines read the videos a project holds in the state volume at the analysis worker's
    # path, read-only; they are not Python services.
    engines = {name for name in mounting if name.startswith('video-engine-')}
    assert engines == {'video-engine-0', 'video-engine-1'}
    assert all(mounts(_services()[name])['/var/lib/openprocessor']['read_only'] for name in engines)
    # The export worker runs Python but never touches the store; it reads a promoted run's best.onnx at
    # the trainer's recorded checkpoint path, so it mounts the state volume read-only.
    assert 'model-export-worker' in mounting
    assert mounts(_services()['model-export-worker'])['/var/lib/openprocessor']['read_only']
    assert mounting - engines - {'model-export-worker'} == set(PYTHON_SERVICES)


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


# The web server names the bucket's address in its content security policy and never calls the
# bucket itself: it reads the address settings and holds no credential.
POLICY_ONLY = ('cropwright',)


def _store_services() -> dict[str, dict[str, Any]]:
    """Every service that carries OP_STORAGE_URL, computed from the parsed file, but for the one
    that only names it."""
    return {
        n: s for n, s in _services().items() if 'OP_STORAGE_URL' in env(s) and n not in POLICY_ONLY
    }


# The settings every store service lists (Compose: variable interpolation with a default,
# https://docs.docker.com/reference/compose-file/interpolation/), so a bucket needs a changed
# `.env` and nothing else. The credential files are read from the mount below.
CREDENTIAL_DIR = '/run/secrets/op_s3'
BUCKET_LINES = {
    'OP_STORAGE_URL': STORE_URL,
    'OP_STORAGE_S3_ENDPOINT': '${OP_STORAGE_S3_ENDPOINT:-}',
    'OP_STORAGE_S3_ALLOW_HTTP': '${OP_STORAGE_S3_ALLOW_HTTP:-false}',
    'OP_STORAGE_S3_REGION': '${OP_STORAGE_S3_REGION:-us-east-1}',
    'OP_STORAGE_S3_ACCESS_KEY_ID_FILE': f'{CREDENTIAL_DIR}/access_key_id',
    'OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE': f'{CREDENTIAL_DIR}/secret_access_key',
}
# Every Python service, with the front's cache root and the direct-upload lines where they are read.
SCRATCH_ROOT = '/var/lib/openprocessor/scratch'
SCRATCH_WRITERS = (
    'api-py',
    'jobs-worker',
    'curation-trainer',
    'media-remux-worker',
    'media-transcode-worker',
    'library-render',
    'backup-worker',
)
EXTRA_LINES = {
    'api': {'OP_STORAGE_CACHE_ROOT': '/data/store-cache'},
    'api-py': {
        'OP_STORAGE_S3_PUBLIC_ENDPOINT': '${OP_STORAGE_S3_PUBLIC_ENDPOINT:-}',
        'OP_UPLOAD_DIRECT': '${OP_UPLOAD_DIRECT:-false}',
    },
    'periodic-worker': {'OP_UPLOAD_DIRECT': '${OP_UPLOAD_DIRECT:-false}'},
}


def test_the_store_services_are_the_front_the_engine_and_the_python_services() -> None:
    assert set(_store_services()) == {'api', 'frame-engine', *PYTHON_SERVICES}


@pytest.mark.parametrize('name', sorted(_store_services()))
def test_every_store_service_lists_the_bucket_lines_and_mounts_the_credentials(name: str) -> None:
    service = _services()[name]
    found = env(service)
    for key, value in {**BUCKET_LINES, **EXTRA_LINES.get(name, {})}.items():
        assert found.get(key) == value, f'{name}: {key}'
    assert mounts(service)[CREDENTIAL_DIR] == {
        'source': 'VAR/storage_s3',  # `mounts` replaces ${OP_SECRETS_DIR:-./secrets} with VAR
        'read_only': True,
        'subpath': None,
    }


@pytest.mark.parametrize('name', sorted(_store_services()))
def test_the_scratch_root_is_set_exactly_where_a_python_service_may_build_files(
    name: str,
) -> None:
    found = env(_services()[name])
    assert ('OP_STORAGE_SCRATCH_ROOT' in found) == (name in PYTHON_SERVICES)
    if name in PYTHON_SERVICES:
        assert found['OP_STORAGE_SCRATCH_ROOT'] == SCRATCH_ROOT


@pytest.mark.parametrize('name', SCRATCH_WRITERS)
def test_the_scratch_folder_is_on_a_writable_volume_in_each_service_that_builds_files(
    name: str,
) -> None:
    mount = mounts(_services()[name])['/var/lib/openprocessor']
    assert SCRATCH_ROOT.startswith('/var/lib/openprocessor/')
    assert mount['source'] == 'openprocessor-state'
    assert not mount['read_only']


def test_the_front_caches_bucket_objects_on_its_own_volume() -> None:
    assert 'openprocessor-store-cache' in _load_compose()['volumes']
    cache = mounts(_services()['api'])['/data/store-cache']
    assert cache == {'source': 'openprocessor-store-cache', 'read_only': False, 'subpath': None}
    others = [n for n, s in _services().items() if n != 'api' and '/data/store-cache' in mounts(s)]
    assert others == []


def test_cropwright_keeps_its_read_only_store_mount_and_gets_no_credentials() -> None:
    service = _services()['cropwright']
    assert mounts(service)['/data/store']['read_only']
    assert CREDENTIAL_DIR not in mounts(service)


def test_cropwright_is_told_where_a_direct_upload_goes() -> None:
    found = env(_services()['cropwright'])
    lines = {
        **{
            k: BUCKET_LINES[k]
            for k in ('OP_STORAGE_URL', 'OP_STORAGE_S3_ENDPOINT', 'OP_STORAGE_S3_REGION')
        },
        **EXTRA_LINES['api-py'],
    }
    assert {name: found.get(name) for name in lines} == lines
    assert not [name for name in found if 'ACCESS_KEY' in name]


def test_no_other_service_mounts_the_credentials() -> None:
    mounting = {n for n, s in _services().items() if CREDENTIAL_DIR in mounts(s)}
    assert mounting == set(_store_services())


def test_no_separate_landing_volume() -> None:
    text = ''.join(p.read_text() for p in compose_files())
    text += ''.join(p.read_text() for p in (REPO_ROOT / 'docker').rglob('compose*.yml'))
    assert 'openprocessor-landing' not in text


def test_the_landing_folder_is_inside_the_store() -> None:
    services = _services()
    assert env(services['api'])['OP_LANDING_ROOT'] == '/data/store/landing'
    assert env(services['frame-engine'])['OP_FRAME_ENGINE_LANDING_ROOT'] == '/data/store/landing'


def test_the_harness_wires_the_store_the_same_way_under_verify_data() -> None:
    services = _load_yaml(HARNESS)['services']
    process_env = _load_yaml(HARNESS)['x-process-env']
    harness_url = '${OP_STORAGE_URL:-file:///verify-data/store}'
    assert process_env['OP_STORAGE_URL'] == harness_url
    for name in ('front', 'frame-engine'):
        assert env(services[name])['OP_STORAGE_URL'] == harness_url
        mount = mounts(services[name])['/verify-data/store']
        assert mount['source'].endswith('/store')
        assert not mount['read_only']
    assert env(services['front'])['OP_LANDING_ROOT'] == '/verify-data/store/landing'
    assert (
        env(services['frame-engine'])['OP_FRAME_ENGINE_LANDING_ROOT']
        == '/verify-data/store/landing'
    )


def test_the_harness_carries_the_bucket_lines_in_its_three_places() -> None:
    """The harness repeats the store settings in the process anchor (every Python process), the
    engine and the front; a YAML anchor is file-local, so each place is checked."""
    doc = _load_yaml(HARNESS)
    creds = '/verify-data/secrets/storage_s3'
    expected = {
        **{k: v for k, v in BUCKET_LINES.items() if k != 'OP_STORAGE_URL'},
        'OP_STORAGE_S3_ACCESS_KEY_ID_FILE': f'{creds}/access_key_id',
        'OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE': f'{creds}/secret_access_key',
    }
    for found in (
        env(doc['services']['frame-engine']),
        env(doc['services']['front']),
        doc['x-process-env'],
    ):
        for key, value in expected.items():
            assert found.get(key) == value, key
    assert doc['x-process-env']['OP_STORAGE_SCRATCH_ROOT'] == '/verify-data/state/scratch'
    assert doc['x-process-env']['OP_UPLOAD_DIRECT'] == '${OP_UPLOAD_DIRECT:-false}'
    assert mounts(doc['services']['front'])[creds]['read_only']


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


def test_the_engine_waits_for_volumes_init_and_not_for_the_python_api() -> None:
    """volumes-init makes the `projects` folder the engine's subpath mount reads, so the engine needs
    nothing from `api-py`: a combined `api` of the home layout holds `api-py` and the engine would
    wait for a container that depends on it (docs/design/v080_rust/07_deployment_layouts_plan.md 3.3)."""
    depends = _services()['frame-engine']['depends_on']
    assert depends == {'volumes-init': {'condition': 'service_completed_successfully'}}
