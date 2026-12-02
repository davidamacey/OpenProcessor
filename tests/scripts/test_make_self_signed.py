"""scripts/tls/make_self_signed.sh: a self-signed certificate for the host names given."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'tls' / 'make_self_signed.sh'


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # fixed script path, test-controlled arguments
        ['bash', str(SCRIPT), *args], capture_output=True, text=True, check=False, timeout=60
    )


def _openssl(*args: str, stdin: Path) -> str:
    done = subprocess.run(  # openssl from PATH on the test host
        ['openssl', *args, '-in', str(stdin)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return done.stdout


def _san(cert: Path) -> set[str]:
    out = _openssl('x509', '-noout', '-ext', 'subjectAltName', stdin=cert)
    return {entry.strip() for entry in out.splitlines()[1].split(',')}


def test_names_and_the_loopback_names_are_in_the_subject_alternative_names(tmp_path: Path) -> None:
    done = _run(str(tmp_path), 'photos.lan', '192.0.2.10')
    assert done.returncode == 0, done.stderr
    assert _san(tmp_path / 'fullchain.pem') == {
        'DNS:photos.lan',
        'IP Address:192.0.2.10',
        'DNS:localhost',
        'IP Address:127.0.0.1',
    }


def test_the_certificate_lives_825_days_and_is_not_a_certificate_authority(tmp_path: Path) -> None:
    assert _run(str(tmp_path), 'photos.lan').returncode == 0
    cert = tmp_path / 'fullchain.pem'
    text = _openssl('x509', '-noout', '-dates', stdin=cert)
    assert re.search(r'notBefore=', text)
    ends = subprocess.run(
        ['openssl', 'x509', '-noout', '-checkend', str(824 * 86400), '-in', str(cert)],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert ends.returncode == 0, 'valid for at least 824 days'
    longer = subprocess.run(
        ['openssl', 'x509', '-noout', '-checkend', str(826 * 86400), '-in', str(cert)],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert longer.returncode == 1, 'but not past 825 days'
    assert 'CA:FALSE' in _openssl('x509', '-noout', '-ext', 'basicConstraints', stdin=cert)


def test_the_key_matches_the_certificate(tmp_path: Path) -> None:
    assert _run(str(tmp_path), 'photos.lan').returncode == 0
    from_cert = _openssl('x509', '-noout', '-pubkey', stdin=tmp_path / 'fullchain.pem')
    from_key = _openssl('pkey', '-pubout', stdin=tmp_path / 'privkey.pem')
    assert from_cert == from_key


def test_it_refuses_to_overwrite_a_certificate_that_is_there(tmp_path: Path) -> None:
    assert _run(str(tmp_path), 'photos.lan').returncode == 0
    before = (tmp_path / 'fullchain.pem').read_bytes()
    again = _run(str(tmp_path), 'photos.lan')
    assert again.returncode != 0
    assert 'already' in again.stderr
    assert (tmp_path / 'fullchain.pem').read_bytes() == before


@pytest.mark.parametrize('bad', ['bad name', 'a;b', '-x', 'a/b', '"q"', ''])
def test_a_name_that_is_not_a_host_or_address_is_refused_and_nothing_is_written(
    tmp_path: Path, bad: str
) -> None:
    done = _run(str(tmp_path), bad)
    assert done.returncode != 0
    assert not (tmp_path / 'fullchain.pem').exists()
    assert not (tmp_path / 'privkey.pem').exists()


def test_it_needs_a_folder_and_at_least_one_name() -> None:
    assert _run().returncode == 2
    assert _run('/nonexistent-folder-for-tls-test').returncode != 0
