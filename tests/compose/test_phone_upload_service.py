"""The phone upload service (chapter 16, lane L-UP): tusd as the compose service ``phone-upload``.

Offline: the compose file is read as data. What this proves that no other test does: the flags that
decide whether a phone's upload can resume, is checked and is answered (hook events, timeouts,
retries, the upload folder), and that the service is hardened and on the store volume the front's
rename needs. The behaviour of tusd itself (the wire, the 104, the final response's headers) is
measured at the wave by the evaluation kit's ``upload`` row.

Docs: tusd configuration https://tus.github.io/tusd/getting-started/configuration/ and hooks
https://tus.github.io/tusd/advanced-topics/hooks/ (flags of v2.10.4, ``cmd/tusd/cli/flags.go``).
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import _services


TUSD_DIGEST = 'sha256:ec682f1113ec5a2855fd537a8c8316a6cef6060c945272396e5199a231693027'
HOOK_URL = 'http://api-py:4613/internal/phone/v1/upload_hooks'
UPLOAD_DIR = '/data/store/phone-uploads'
PUBLISH = '${OP_CROPWRIGHT_BIND_ADDRESS:-${OP_UI_BIND_ADDRESS:-${OP_BIND_ADDRESS:-127.0.0.1}}}'
_GO_DURATION = re.compile(r'^(\d+)(s|m)$')


@pytest.fixture(scope='module')
def svc() -> dict[str, Any]:
    return _services()['phone-upload']


def _flags(svc: dict[str, Any]) -> dict[str, str]:
    """``-name=value`` and bare ``-name`` arguments of the command, by name."""
    flags: dict[str, str] = {}
    for argument in svc['command']:
        name, _, value = str(argument).lstrip('-').partition('=')
        flags[name] = value
    return flags


def _seconds(duration: str) -> int:
    found = _GO_DURATION.match(duration)
    assert found, f'{duration!r} is not a whole Go duration in seconds or minutes'
    return int(found.group(1)) * (60 if found.group(2) == 'm' else 1)


def test_the_image_is_tusd_2_10_4_pinned_by_digest(svc: dict[str, Any]) -> None:
    assert svc['image'] == f'${{TUSD_IMAGE:-tusproject/tusd:v2.10.4@{TUSD_DIGEST}}}'


def test_it_runs_as_a_non_root_user_with_no_capability(svc: dict[str, Any]) -> None:
    assert svc['user'] == '${OP_UID:-1000}:${OP_GID:-1000}'
    assert 'no-new-privileges:true' in svc['security_opt']
    assert svc['cap_drop'] == ['ALL']
    assert not svc.get('cap_add')
    assert svc['read_only'] is True


def test_it_starts_with_the_stack_and_restarts(svc: dict[str, Any]) -> None:
    assert not svc.get('profiles')
    assert svc['restart'] == 'always'
    assert svc['logging'] == _services()['api']['logging']
    assert svc['healthcheck']['test'][0] == 'CMD-SHELL'
    assert '/metrics' in svc['healthcheck']['test'][1]


def test_the_port_is_published_under_the_bind_address(svc: dict[str, Any]) -> None:
    """Published where the web app is: the installer's LAN default moves only Cropwright
    (OP_CROPWRIGHT_BIND_ADDRESS, ``openprocessor network lan``), and the phone signs in there and is told to
    upload to the same host, so the upload port follows the web app."""
    assert svc['ports'] == [f'{PUBLISH}:${{PHONE_UPLOAD_PORT:-4617}}:4617']
    assert _services()['cropwright']['ports'][0].startswith(f'{PUBLISH}:')
    assert _flags(svc)['port'] == '4617'


def test_the_hooks_are_the_three_the_service_answers(svc: dict[str, Any]) -> None:
    flags = _flags(svc)
    assert flags['hooks-http'] == HOOK_URL
    # pre-finish is off by default in tusd; the card needs it for the adopt and the ingest
    assert set(flags['hooks-enabled-events'].split(',')) == {
        'pre-create',
        'pre-finish',
        'post-terminate',
    }
    assert flags['hooks-http-forward-headers'] == 'Authorization'


def test_a_hook_is_never_retried_and_may_outlast_the_default(svc: dict[str, Any]) -> None:
    flags = _flags(svc)
    # a retried pre-finish would adopt and ingest the same file twice
    assert flags['hooks-http-retry'] == '0'
    hook = _seconds(flags['hooks-http-timeout'])
    assert hook > 15, 'the default 15 s is too short for a 400 MB file'
    # tusd cuts the final PATCH at -network-timeout, so it must outlast the hook
    assert _seconds(flags['network-timeout']) > hook


def test_the_upload_url_is_a_capability_and_serves_nothing_back(svc: dict[str, Any]) -> None:
    flags = _flags(svc)
    assert 'disable-download' in flags
    assert 'disable-cors' in flags
    assert 'behind-proxy' not in flags, 'nothing is in front of tusd'
    assert flags['enable-experimental-protocol'] == ''
    assert flags['base-path'] == '/phone/v1/uploads/'


def test_the_limit_is_the_served_one_not_a_second_copy(svc: dict[str, Any]) -> None:
    assert _flags(svc)['max-size'] == '${OP_PHONE_UPLOAD_MAX_BYTES:-4294967296}'


def test_the_upload_folder_is_on_the_store_volume_and_made_by_volumes_init(
    svc: dict[str, Any],
) -> None:
    assert _flags(svc)['upload-dir'] == f'${{OP_PHONE_UPLOAD_ROOT:-{UPLOAD_DIR}}}'
    assert 'openprocessor-store:/data/store' in svc['volumes']
    init_script = ' '.join(_services()['volumes-init']['command'])
    assert 'mkdir -p ' in init_script
    assert UPLOAD_DIR in init_script.split()
    assert '/data/store/landing' in init_script.split()


def test_the_front_names_the_same_folder(svc: dict[str, Any]) -> None:
    front = _services()['api']['environment']
    assert f'OP_PHONE_UPLOAD_ROOT=${{OP_PHONE_UPLOAD_ROOT:-{UPLOAD_DIR}}}' in front


def test_tls_files_are_mounted_read_only_and_served_by_tusd_itself(svc: dict[str, Any]) -> None:
    tls = next(
        v for v in svc['volumes'] if isinstance(v, dict) and v['target'] == '/run/secrets/op_tls'
    )
    assert tls['source'] == '${OP_SECRETS_DIR:-./secrets}/tls'
    assert tls['read_only'] is True
    # a missing folder fails the start loudly; Docker would otherwise create it root-owned
    assert tls['bind']['create_host_path'] is False
    script = svc['entrypoint'][2]
    assert '-tls-certificate /run/secrets/op_tls/fullchain.pem' in script
    assert '-tls-key /run/secrets/op_tls/privkey.pem' in script
    # a single script and a shell, so tusd is exec'd and receives the signals
    assert svc['entrypoint'][:2] == ['/bin/sh', '-c']
    assert 'exec tusd "$$@" $$tls' in script


def test_without_tls_files_it_refuses_a_non_loopback_publish_address(
    svc: dict[str, Any],
) -> None:
    script = svc['entrypoint'][2]
    assert svc['environment']['OP_PHONE_UPLOAD_PUBLISH_ADDRESS'] == PUBLISH
    assert '127.*|localhost|::1' in script
    assert 'exit 1' in script


def test_it_waits_for_the_volumes_and_the_api(svc: dict[str, Any]) -> None:
    depends = svc['depends_on']
    assert depends['volumes-init']['condition'] == 'service_completed_successfully'
    assert depends['api']['condition'] == 'service_healthy'
    assert svc['networks'] == ['triton_net']


def test_the_sweep_may_write_in_the_upload_folder_and_nowhere_else_in_the_store() -> None:
    """tusd has no expiry: the periodic worker removes old uploads, through a subpath mount of the one folder."""
    mounts = _services()['periodic-worker']['volumes']
    assert 'openprocessor-store:/data/store:ro' in mounts
    folder = [m for m in mounts if isinstance(m, dict) and m['target'] == UPLOAD_DIR]
    assert folder == [
        {
            'type': 'volume',
            'source': 'openprocessor-store',
            'target': UPLOAD_DIR,
            'volume': {'subpath': 'phone-uploads'},
        }
    ]
    assert 'read_only' not in folder[0]
