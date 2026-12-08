"""The optional local S3 server (compose profile ``s3local``) and the harness overlay that puts the
product's store on a bucket (lane BK8b). Parsed YAML and one ``docker compose config`` render; no
container runs.

Docs: Compose profiles https://docs.docker.com/compose/how-tos/profiles/ ; healthcheck and
``depends_on`` conditions https://docs.docker.com/reference/compose-file/services/ ; Silo's
``mcli`` pages https://silo.pgsty.com/reference/minio-mc/ (``mb``, ``cors``, ``ilm rule add``) and
https://silo.pgsty.com/reference/minio-mc-admin/ (``user add``, ``policy create``, ``policy attach``).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services


if TYPE_CHECKING:
    from pathlib import Path

HARNESS_DIR = REPO_ROOT / 'docker' / 'test'
PROFILE = 's3local'
SERVER, INIT, SETUP = 's3-local', 's3-local-init', 's3-local-setup'
RUN_AS = '${OP_UID:-1000}:${OP_GID:-1000}'
IMAGE_ROW = re.compile(r'"s3_local\|S3_LOCAL_IMAGE\|third\|([^"|]+)"')
# The actions the product's store needs (BK5a's start check reads the versioning state).
BUCKET_ACTIONS = ('s3:ListBucket', 's3:GetBucketLocation', 's3:GetBucketVersioning')
BUCKET_UPLOAD_ACTIONS = ('s3:ListBucketMultipartUploads',)
OBJECT_ACTIONS = (
    's3:GetObject',
    's3:PutObject',
    's3:DeleteObject',
    's3:AbortMultipartUpload',
    's3:ListMultipartUploadParts',
)


def _row_image() -> str:
    match = IMAGE_ROW.search((REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh').read_text())
    assert match, 'scripts/lib/image_keys.sh has no s3_local row'
    return match.group(1)


def _script(name: str) -> str:
    command = _services()[name]['command']
    assert isinstance(command, list)
    assert len(command) == 1, 'the script is the one argument of the bash -c entrypoint'
    return str(command[0])


def test_both_services_are_in_the_off_by_default_profile() -> None:
    """The names are kept from the first commit (the parity ledger sees a rename as a delete): the
    profile holds the server, its volume one-shot and its setup one-shot."""
    services = _services()
    for name in (SERVER, INIT, SETUP):
        assert services[name]['profiles'] == [PROFILE]
    users = [
        name
        for name, spec in services.items()
        if name not in (SERVER, INIT, SETUP) and SERVER in str(spec.get('depends_on', ''))
    ]
    assert users == [], 'a service of the default stack would pull the local server in'


def test_the_server_port_is_published_on_the_bind_address() -> None:
    assert _services()[SERVER]['ports'] == [
        '${OP_BIND_ADDRESS:-127.0.0.1}:${S3_LOCAL_PORT:-4614}:9000'
    ]


def test_the_init_runs_once_after_the_server_is_healthy() -> None:
    """The one-shot that waits for the server is the setup (`s3-local-setup`)."""
    setup = _services()[SETUP]
    assert setup['depends_on'] == {SERVER: {'condition': 'service_healthy'}}
    assert setup['restart'] == 'no'
    assert _services()[SERVER]['healthcheck']['test'][0] == 'CMD'


def test_only_the_volume_init_is_root_and_the_server_waits_for_it() -> None:
    """The image's /data is root-owned, so a one-shot hands the new volume to the installing user
    (OP_UID/OP_GID, the way valkey runs) before the server, which runs as that user, starts."""
    services = _services()
    init = services[INIT]
    assert init['user'] == '0:0'
    assert init['cap_add'] == ['CHOWN']
    assert init['restart'] == 'no'
    assert init['volumes'] == ['openprocessor-s3-local:/data']
    assert init['command'] == [f'chown {RUN_AS} /data']
    assert services[SERVER]['depends_on'][INIT] == {'condition': 'service_completed_successfully'}
    for name in (SERVER, SETUP):
        assert services[name]['user'] == RUN_AS, name
        assert not services[name].get('cap_add'), name


def test_the_default_image_is_the_row_of_the_image_table_and_the_harness_runs_the_same_release() -> (
    None
):
    ref = _row_image()
    for name in (SERVER, INIT, SETUP):
        assert _services()[name]['image'] == f'${{S3_LOCAL_IMAGE:-{ref}}}'
    harness = _load_yaml(HARNESS_DIR / 'compose.s3.yml')['services']['minio']['image']
    assert harness.split('@', 1)[0] == ref, (
        'the throwaway overlay and the profile share one release'
    )


def test_the_data_is_a_named_volume_and_the_root_keys_come_from_files() -> None:
    spec = _services()[SERVER]
    assert 'openprocessor-s3-local' in _load_yaml(REPO_ROOT / 'docker-compose.yml')['volumes']
    assert 'openprocessor-s3-local:/data' in spec['volumes']
    assert (
        '${OP_SECRETS_DIR:-./secrets}/storage_s3_local:/run/secrets/op_s3_local:ro'
        in spec['volumes']
    )
    env = (
        ' '.join(spec['environment'])
        if isinstance(spec['environment'], list)
        else str(spec['environment'])
    )
    assert 'MINIO_ROOT_USER' not in env, (
        'a root key in the compose file would show in `docker inspect`'
    )
    script = _script(SERVER)
    assert '/run/secrets/op_s3_local/root_user' in script
    assert '/run/secrets/op_s3_local/root_password' in script
    assert script.rstrip().endswith('exec silo server /data'), 'the server is the container process'
    assert re.search(r'-s "[^"]*"\s*\]\]\s*\|\|', script), (
        'an empty key file refuses to start, never the default key'
    )


def test_the_server_allows_the_cropwright_origin() -> None:
    env = _services()[SERVER]['environment']
    value = (
        dict(e.split('=', 1) for e in env)['MINIO_API_CORS_ALLOW_ORIGIN']
        if isinstance(env, list)
        else env['MINIO_API_CORS_ALLOW_ORIGIN']
    )
    assert '${OP_CROPWRIGHT_PORT:-5184}' in value


def test_the_servers_are_hardened() -> None:
    for name in (SERVER, INIT, SETUP):
        spec = _services()[name]
        assert 'no-new-privileges:true' in spec['security_opt']
        assert spec['cap_drop'] == ['ALL']
        assert not spec.get('privileged')
        assert not spec.get('ports') or name == SERVER


def test_the_init_makes_the_bucket_the_limited_user_the_lifecycle_rule_and_the_cors_rule() -> None:
    spec = _services()[SETUP]
    script = _script(SETUP)
    mounts = spec['volumes']
    assert '${OP_SECRETS_DIR:-./secrets}/storage_s3:/run/secrets/op_s3_app:ro' in mounts
    assert '${OP_SECRETS_DIR:-./secrets}/storage_s3_local:/run/secrets/op_s3_local:ro' in mounts
    assert 'MC_HOST_local=' in script, (
        'the alias is an exported variable, never an `alias set` argument'
    )
    assert 'alias set' not in script
    assert 'S3_LOCAL_STORE_URL' in script
    assert (
        _services()[SETUP]['environment'][0]
        == 'S3_LOCAL_STORE_URL=${OP_STORAGE_URL:-file:///data/store}'
    )
    for verb in (
        'mcli mb --ignore-existing',
        'mcli admin user add',
        'mcli admin policy create',
        'mcli admin policy attach',
        'mcli ilm rule add --prefix incoming/ --expire-days 1',
        'mcli cors set',
    ):
        assert verb in script, verb
    for action in (*BUCKET_ACTIONS, *BUCKET_UPLOAD_ACTIONS, *OBJECT_ACTIONS):
        assert f'"{action}"' in script, action
    assert 'arn:aws:s3:::%s/*' in script, 'object actions reach the one bucket only'
    assert '<ExposeHeader>ETag</ExposeHeader>' in script


def test_the_init_fails_closed_and_probes_the_server_features_other_lanes_need() -> None:
    script = _script(SETUP)
    assert 'set -euo pipefail' in script
    assert script.count('-s "/run/secrets/') >= 1 or '[[ -s ' in script, 'an empty key file refuses'
    assert 'If-None-Match: *' in script, 'create-only put (lane BK1)'
    assert 'Access-Control-Request-Method' in script, 'a browser preflight (lane BK11)'
    assert 'cors get' in script, 'the stored rule exposes ETag (lane BK11)'


# ---- the harness overlay -------------------------------------------------------------------------

STORE_OVERLAY = HARNESS_DIR / 'compose.store-s3.yml'
STORE_SETUP = 'store-bucket-setup'
"""The overlay's one-shot that makes the bucket; every other overlay service is a reader."""


def _store_readers() -> set[str]:
    """Every harness service whose environment carries OP_STORAGE_URL, from the parsed file."""
    harness = _load_yaml(HARNESS_DIR / 'compose.yml')
    found = set()
    for name, spec in harness['services'].items():
        env = spec.get('environment') or {}
        keys = env if isinstance(env, dict) else {e.split('=', 1)[0] for e in env}
        if 'OP_STORAGE_URL' in keys:
            found.add(name)
    return found


def _env(spec: dict[str, Any]) -> dict[str, str]:
    env = spec['environment']
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(e.split('=', 1) for e in env)


def test_the_store_overlay_covers_every_service_that_reads_the_store() -> None:
    overlay = _load_yaml(STORE_OVERLAY)['services']
    assert set(overlay) - {STORE_SETUP} == _store_readers()


def test_the_store_overlay_points_the_store_at_the_throwaway_server_with_its_fixed_keys() -> None:
    s3 = _load_yaml(HARNESS_DIR / 'compose.s3.yml')
    keys = {
        e.split('=', 1)[0]: e.split('=', 1)[1]
        for e in s3['x-s3-client']['environment']
        if e.startswith('AWS_')
    }
    overlay = _load_yaml(STORE_OVERLAY)['services']
    for name, spec in overlay.items():
        if name == STORE_SETUP:
            continue
        env = _env(spec)
        assert env['OP_STORAGE_URL'] == 's3://op-store-test', name
        assert env['OP_STORAGE_S3_ENDPOINT'] == 'http://minio:9000', name
        assert env['OP_STORAGE_S3_ALLOW_HTTP'] == 'true', name
        for key, value in keys.items():
            assert env[key] == value, f'{name} {key}'


@pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')
def test_the_store_overlay_renders_with_the_harness_base_and_the_s3_overlay(tmp_path: Path) -> None:
    folder = tmp_path / 'docker' / 'test'
    folder.mkdir(parents=True)
    for name in ('compose.yml', 'compose.s3.yml', 'compose.store-s3.yml'):
        shutil.copy(HARNESS_DIR / name, folder / name)
    done = subprocess.run(
        [
            'docker',
            'compose',
            '-p',
            'op-store-s3-check',
            '-f',
            'compose.yml',
            '-f',
            'compose.s3.yml',
            '-f',
            'compose.store-s3.yml',
            '--profile',
            '*',
            'config',
            '--format',
            'json',
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp'},
        cwd=folder,
    )
    services = json.loads(done.stdout)['services']
    for name in _store_readers():
        env = services[name]['environment']
        assert env['OP_STORAGE_URL'] == 's3://op-store-test', name
        assert env['OP_STORAGE_S3_ENDPOINT'] == 'http://minio:9000', name
        assert env['AWS_ACCESS_KEY_ID'] == 'verify-s3-access', name
    assert 'minio' in services


def test_the_store_overlay_makes_its_bucket_before_any_reader_starts() -> None:
    # The API refuses a store whose bucket versioning cannot be read (NoSuchBucket included), so the
    # bucket exists before any reader starts; the tests' own make-if-missing comes too late.
    overlay = _load_yaml(STORE_OVERLAY)
    setup = overlay['services'][STORE_SETUP]
    assert setup['profiles'] == ['s3test']
    assert setup['depends_on'] == {'minio': {'condition': 'service_healthy'}}
    script = '\n'.join(setup['command']) if isinstance(setup['command'], list) else setup['command']
    assert 'mcli mb --ignore-existing' in script
    assert 'op-store-test' in script
    assert 'alias set' not in script
    for name in _store_readers():
        waits = overlay['services'][name].get('depends_on', {})
        assert waits.get(STORE_SETUP) == {'condition': 'service_completed_successfully'}, name
