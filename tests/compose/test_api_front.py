"""The API port is served by the Rust front (service `api`, `op-server api`); the Python API runs
behind it (service `api-py`, internal port 4613, not published) and every request the front does
not own is forwarded there (plan 18a, slice R1a)."""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services, compose_files, overlay
from compose.test_store_volume import mounts


def _env(name: str) -> dict[str, str]:
    entries = _services()[name]['environment']
    return dict(e.split('=', 1) for e in entries if '=' in e)


def _mounts(service: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return mounts(service)


def test_the_front_runs_the_server_binary_in_its_api_role() -> None:
    front = _services()['api']
    assert front['image'].startswith('${OP_SERVER_IMAGE:-')
    version = (REPO_ROOT / 'VERSION').read_text().strip()
    assert front['image'].endswith(f'openprocessor-server:${{OP_IMAGE_TAG:-{version}}}}}')
    assert front['command'] == ['api']


def test_only_the_front_publishes_the_api_port() -> None:
    services = _services()
    assert services['api']['ports'] == ['${OP_BIND_ADDRESS:-127.0.0.1}:${API_PORT:-4603}:8000']
    assert not services['api-py'].get('ports')


def test_the_front_forwards_to_the_python_api_on_its_internal_port() -> None:
    services = _services()
    assert _env('api')['OP_PY_API_URL'] == 'http://api-py:4613'
    command = [str(a) for a in services['api-py']['command']]
    assert '--port=4613' in command
    assert '--port=8000' not in command
    probe = services['api-py']['healthcheck']['test'][-1]
    assert probe.count('localhost:4613/live') == 1
    assert '/ready' not in probe


def test_the_front_starts_after_the_python_api_is_healthy() -> None:
    depends_on = _services()['api']['depends_on']
    assert depends_on == {
        'api-py': {'condition': 'service_healthy'},
        # its `projects` subpath mount needs the folder to exist (tests/compose/test_first_mount_race.py)
        'volumes-init': {'condition': 'service_completed_successfully'},
    }


def test_the_front_is_healthy_when_the_python_api_answers_through_it() -> None:
    check = _services()['api']['healthcheck']
    # Health is liveness: `/` is forwarded to the Python API and asks no dependency. `/ready`
    # answers 503 until the served models are READY, which would leave a fresh install
    # "unhealthy" while it only loads them. The front's own `/live` would not reach the Python API.
    assert check['test'] == ['CMD', 'op-server', 'health', '--path', '/', '--timeout-s', '9']
    assert check['timeout'] == '10s'


def test_every_caller_inside_the_network_reaches_the_front_on_the_old_address() -> None:
    services = _services()
    aliases = services['api']['networks']['op_net']['aliases']
    assert 'op-api' in aliases
    assert 'networks' in services['api-py']
    assert 'aliases' not in str(services['api-py']['networks'])
    assert 'OP_API_LOOPBACK_URL=http://api:8000' in services['jobs-worker']['environment']


def test_the_front_gets_the_whole_env_file_so_a_retired_variable_in_it_is_refused() -> None:
    env_file = _services()['api']['env_file']
    assert any(entry.get('path') == './.env' for entry in env_file)


def test_the_front_runs_without_privileges_and_without_a_writable_filesystem() -> None:
    front = _services()['api']
    assert 'no-new-privileges:true' in front['security_opt']
    assert front['cap_drop'] == ['ALL']
    assert front['read_only'] is True
    assert not front.get('privileged')
    # The writable mounts are the store and the cache of bucket objects (lane BK8a); everything else
    # the front mounts is read-only.
    writable = [t for t, m in _mounts(front).items() if not m['read_only']]
    assert writable == ['/data/store', '/data/store-cache']
    assert front['tmpfs'] == ['/tmp']


def test_the_front_gets_as_long_to_stop_as_uvicorn_gave_requests() -> None:
    assert _services()['api']['stop_grace_period'] == '35s'


def test_the_dev_overlay_builds_the_front_from_its_own_dockerfile() -> None:
    dev = _load_yaml(overlay('dev'))['services']
    build = dev['api']['build']
    assert build['dockerfile'] == 'docker/op-server/Dockerfile'
    assert build['additional_contexts'] == {'contracts_json': './contracts/json'}
    assert dev['api-py']['build']['target'] == 'api'


def _stages(text: str) -> list[str]:
    return re.findall(r'^FROM\s+(\S+)(?:\s+AS\s+\S+)?', text, flags=re.M)


def test_the_server_image_is_multi_stage_slim_non_root_and_carries_exiftool() -> None:
    dockerfile = (REPO_ROOT / 'docker' / 'op-server' / 'Dockerfile').read_text()
    stages = _stages(dockerfile)
    assert len(stages) == 3, stages
    assert all('@sha256:' in stage for stage in stages), 'every base is pinned by digest'
    assert all('slim' in stage.split(':', 1)[1] for stage in stages), 'slim bases'
    runtime = dockerfile.rsplit('\nFROM ', 1)[1]
    assert re.search(r'^USER\s+(?!root)\S+', runtime, flags=re.M)
    assert 'libimage-exiftool-perl' not in dockerfile, 'ExifTool is the pinned release'
    assert 'COPY --from=exiftool /opt/exiftool /opt/exiftool' in runtime
    # What the binary needs at run time: Perl (ExifTool runs on it),
    # `setpriv` (util-linux) which starts every ExifTool child with --pdeathsig, and the CA
    # certificates rustls's platform verifier reads for S3 (debian slim ships none). No libssl:
    # TLS is rustls with ring, and Cargo.lock holds no openssl crate.
    install = runtime.split('apt-get install', 1)[1].split('&&', 1)[0]
    assert 'ca-certificates' in install
    assert 'util-linux' in install
    assert 'libssl' not in install
    assert 'openssl' not in install
    assert 'ENTRYPOINT ["op-server"]' in runtime
    assert 'HEALTHCHECK' in runtime
    assert 'cargo build --release --locked' in dockerfile


def test_the_image_key_table_builds_the_server_image_from_its_dockerfile() -> None:
    table = (REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh').read_text()
    row = '"server|OP_SERVER_IMAGE|build|docker/op-server/Dockerfile|openprocessor-server|"'
    assert row in table


def test_the_python_api_keeps_its_gpu_and_replica_settings() -> None:
    spec: dict[str, Any] = _services()['api-py']
    assert spec['deploy']['replicas'] == '${OP_API_REPLICAS:-1}'
    device = spec['deploy']['resources']['reservations']['devices'][0]
    assert device['device_ids'] == ['${API_GPU_ID:-0}']


def test_the_s3_tryout_overlay_configures_the_container_that_reads_s3() -> None:
    """The overlay is for the live harness: its front reads the objects (``op_storage``) and its
    Python API (service ``api`` there) lists and checks them, and its jobs worker runs a bulk
    ingest over a bucket prefix."""
    overlay = _load_yaml(REPO_ROOT / 'docker/test/compose.s3.yml')['services']
    readers = [name for name in overlay if name != 'minio']
    assert readers == ['api', 'front', 'jobs-worker']
    for name in readers:
        assert any('OP_S3_ENDPOINT_URL' in entry for entry in overlay[name]['environment'])
        assert 'env_file' not in overlay[name]  # no secret file: the credentials are fixed literals
        assert any(e.startswith('AWS_SECRET_ACCESS_KEY=') for e in overlay[name]['environment'])
    harness = _load_yaml(REPO_ROOT / 'docker/test/compose.yml')['services']
    assert set(overlay) - {'minio'} <= set(harness)


def test_the_front_has_the_folder_and_listener_variables() -> None:
    front = _env('api')
    assert front['OP_LANDING_ROOT'] == '/data/store/landing'
    assert front['OP_SOURCE_ROOT'] == '/data/keys'
    assert front['OP_API_INTERNAL_LISTEN'] == '0.0.0.0:8001'
    engine = _env('frame-engine')
    assert engine['OP_FRAME_ENGINE_LANDING_ROOT'] == '/data/store/landing'
    assert engine['OP_FRAME_ENGINE_SOURCE_ROOT'] == '/data/keys'


@pytest.mark.parametrize(
    'name',
    [
        'api-py',
        'jobs-worker',
        'interactive-worker',
        'curation-detection-worker',
        'curation-auto-label-worker',
        'curation-assist-loop-worker',
    ],
)
def test_python_reaches_the_fronts_internal_listener(name: str) -> None:
    assert 'OP_PHOTO_PATH_URL=http://api:8001' in _services()[name]['environment']


def test_the_internal_listener_is_never_published() -> None:
    for path in [
        *compose_files(),
        *(REPO_ROOT / 'docker').rglob('compose*.yml'),
    ]:
        for name, svc in (_load_yaml(path).get('services') or {}).items():
            for port in svc.get('ports') or []:
                text = str(port)
                if name not in ('api', 'front'):
                    continue  # the frame engine, the engine and the scale proxy use 8001 for their own ports
                assert not re.search(r':8001(/|$)', text), (path.name, name, port)
