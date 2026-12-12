"""The phone-upload healthcheck probes the scheme the service really serves, and only that one.

tusd serves https when the TLS files under ``secrets/tls`` exist (the entrypoint passes ``-tls-certificate``) and
plain http otherwise (loopback only). The check tried plain http first, so a TLS install logged "client sent an
HTTP request to an HTTPS server" every 30 seconds. It now chooses by the same files as the entrypoint. The test
runs the compose command with a recording ``wget`` and the TLS folder pointed at a temporary one.
"""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING

import pytest

from compose._helpers import _services


if TYPE_CHECKING:
    from pathlib import Path

TLS_DIR = '/run/secrets/op_tls'


def _run(tmp_path: Path, *, with_tls: bool, wget_exit: int = 0) -> tuple[int, list[str]]:
    """Run the healthcheck with ``wget`` replaced by a recorder; ``(exit code, the arguments of each wget call)``."""
    command = _services()['phone-upload']['healthcheck']['test'][1]
    tls = tmp_path / 'tls'
    tls.mkdir()
    if with_tls:
        (tls / 'fullchain.pem').write_text('cert')
        (tls / 'privkey.pem').write_text('key')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    log = tmp_path / 'wget.log'
    recorder = bin_dir / 'wget'
    recorder.write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit {wget_exit}\n')
    recorder.chmod(0o755)
    done = subprocess.run(
        ['/bin/sh', '-c', command.replace(TLS_DIR, str(tls))],
        env={**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}'},
        check=False,
        capture_output=True,
        timeout=20,
    )
    return done.returncode, log.read_text().splitlines() if log.exists() else []


def test_with_the_tls_files_only_https_is_asked(tmp_path: Path) -> None:
    code, (asked,) = _run(tmp_path, with_tls=True)
    assert code == 0
    assert asked.endswith('https://127.0.0.1:4617/metrics')


def test_without_the_tls_files_only_http_is_asked(tmp_path: Path) -> None:
    code, (asked,) = _run(tmp_path, with_tls=False)
    assert code == 0
    assert asked.endswith(' http://127.0.0.1:4617/metrics')


@pytest.mark.parametrize('with_tls', [True, False])
def test_a_failing_probe_fails_the_check_after_one_try(tmp_path: Path, with_tls: bool) -> None:
    code, asked = _run(tmp_path, with_tls=with_tls, wget_exit=1)
    assert code != 0
    assert len(asked) == 1
