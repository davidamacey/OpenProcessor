"""The installer's sign-in steps (chapter 13): OP_PUBLIC_URL for a published bind, the certificate choice and its
HSTS setting, and the install owner's one-time setup link (printed only while the owner is waiting to set up)."""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, env_file
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib' / 'setup_access.sh'
URL = 'https://photos.example.test:5184'


def test_a_published_bind_needs_the_address_people_open(shimmed: Shimmed) -> None:
    refused = configure(shimmed, '--bind', '0.0.0.0', OP_ALLOW_PUBLIC_BIND='1')
    assert refused.returncode == 9
    assert 'OP_PUBLIC_URL=https://host[:port]' in refused.stderr
    ok = configure(shimmed, '--bind', '0.0.0.0', OP_ALLOW_PUBLIC_BIND='1', OP_PUBLIC_URL=URL)
    assert ok.returncode == 0, ok.stderr
    assert env_file(shimmed)['OP_PUBLIC_URL'] == URL


@pytest.mark.parametrize(
    'bad', ['photos.example.test', 'https://host/path', 'ftp://host', 'https://a b']
)
def test_a_public_url_that_is_not_an_origin_is_refused(shimmed: Shimmed, bad: str) -> None:
    done = configure(shimmed, '--bind', '0.0.0.0', OP_ALLOW_PUBLIC_BIND='1', OP_PUBLIC_URL=bad)
    assert done.returncode == 2
    assert 'OP_PUBLIC_URL must be an origin' in done.stderr


def test_a_loopback_install_asks_for_no_address(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--local-only')
    assert done.returncode == 0, done.stderr
    assert 'OP_PUBLIC_URL' not in env_file(shimmed)


def _tls(shimmed: Shimmed) -> Path:
    return shimmed.root / 'inst' / 'secrets' / 'tls'


def _bind(shimmed: Shimmed, **env: str):
    return configure(
        shimmed,
        '--bind',
        '192.0.2.10',
        tiers='cropwright',
        OP_ALLOW_PUBLIC_BIND='1',
        OP_PUBLIC_URL=URL,
        **env,
    )


def test_no_certificate_says_so_and_leaves_hsts_off(shimmed: Shimmed) -> None:
    done = _bind(shimmed)
    assert done.returncode == 0, done.stderr
    assert 'cross your network in clear text' in done.stderr
    assert env_file(shimmed)['OP_TLS_HSTS'] == 'false'


def test_a_supplied_certificate_turns_hsts_on(shimmed: Shimmed) -> None:
    assert _bind(shimmed).returncode == 0
    _tls(shimmed).mkdir(parents=True, exist_ok=True)
    for name in ('fullchain.pem', 'privkey.pem'):
        (_tls(shimmed) / name).write_text('x\n')
    done = _bind(shimmed)
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_TLS_HSTS'] == 'true'


def test_a_self_signed_certificate_keeps_hsts_off_and_says_why(shimmed: Shimmed) -> None:
    assert _bind(shimmed).returncode == 0
    _tls(shimmed).mkdir(parents=True, exist_ok=True)
    for name in ('fullchain.pem', 'privkey.pem'):
        (_tls(shimmed) / name).write_text('x\n')
    (shimmed.root / 'inst' / '.install' / 'self_signed_tls').write_text('')
    done = _bind(shimmed)
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_TLS_HSTS'] == 'false'
    assert 'browsers warn once and passkeys will not work' in done.stderr


def _link_step(tmp_path: Path, status: str) -> subprocess.CompletedProcess[str]:
    """Run print_owner_setup_link with a curl that answers ``status`` and a CLI that prints a marker."""
    shim = tmp_path / 'bin'
    shim.mkdir()
    (shim / 'curl').write_text(f"#!/bin/sh\nprintf '%s' '{status}'\n")
    (tmp_path / 'openprocessor').write_text('#!/bin/sh\necho "LINK-PRINTED $*"\n')
    for f in (shim / 'curl', tmp_path / 'openprocessor'):
        f.chmod(0o755)
    (tmp_path / '.env').write_text('API_PORT=4603\n')
    script = (
        f'OP_DIR="{tmp_path}"; ENV_FILE="{tmp_path}/.env"; '
        'log_info() { echo "$*"; }; log_warn() { echo "$*" >&2; }; log_step() { echo "== $*"; }; '
        f'read_env_var() {{ sed -n "s/^$2=//p" "$1"; }}; source "{LIB}"; '
        'print_owner_setup_link 127.0.0.1'
    )
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, 'PATH': f'{shim}:{os.environ["PATH"]}'},
    )


def test_the_link_is_printed_while_the_owner_waits(tmp_path: Path) -> None:
    done = _link_step(tmp_path, '{"setup_required":true}')
    assert done.returncode == 0, done.stderr
    assert 'LINK-PRINTED user setup-link' in done.stdout


def test_no_link_is_printed_for_an_owner_who_has_set_up(tmp_path: Path) -> None:
    done = _link_step(tmp_path, '{"setup_required":false}')
    assert done.returncode == 0, done.stderr
    assert 'LINK-PRINTED' not in done.stdout
    assert 'reset-link' in done.stdout
