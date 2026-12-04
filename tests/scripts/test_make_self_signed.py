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


# --- --ca: the certificate is signed by a local authority a device trusts once -------------


def _ca_run(ca: Path, out: Path, *names: str) -> subprocess.CompletedProcess[str]:
    return _run('--ca', str(ca), str(out), *names)


def test_a_ca_signed_certificate_verifies_against_the_ca_and_names_every_address(
    tmp_path: Path,
) -> None:
    ca, out = tmp_path / 'ca', tmp_path / 'tls'
    ca.mkdir()
    out.mkdir()
    done = _ca_run(ca, out, '192.0.2.20', '192.0.2.7', 'photos-host')
    assert done.returncode == 0, done.stderr
    assert _san(out / 'fullchain.pem') == {
        'IP Address:192.0.2.20',
        'IP Address:192.0.2.7',
        'DNS:photos-host',
        'DNS:localhost',
        'IP Address:127.0.0.1',
    }
    verified = subprocess.run(
        ['openssl', 'verify', '-CAfile', str(ca / 'ca.pem'), str(out / 'fullchain.pem')],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert 'CA:FALSE' in _openssl(
        'x509', '-noout', '-ext', 'basicConstraints', stdin=out / 'fullchain.pem'
    )
    assert 'CA:TRUE' in _openssl('x509', '-noout', '-ext', 'basicConstraints', stdin=ca / 'ca.pem')


def test_the_ca_key_is_private_and_the_ca_is_reused_for_a_later_certificate(tmp_path: Path) -> None:
    ca, first, second = tmp_path / 'ca', tmp_path / 'one', tmp_path / 'two'
    for folder in (ca, first, second):
        folder.mkdir()
    assert _ca_run(ca, first, '192.0.2.20').returncode == 0
    assert (ca / 'ca.key').stat().st_mode & 0o777 == 0o600
    authority = (ca / 'ca.pem').read_bytes()
    assert _ca_run(ca, second, '192.0.2.21').returncode == 0
    assert (ca / 'ca.pem').read_bytes() == authority
    for cert in (first, second):
        ok = subprocess.run(
            ['openssl', 'verify', '-CAfile', str(ca / 'ca.pem'), str(cert / 'fullchain.pem')],
            capture_output=True,
            check=False,
            timeout=30,
        )
        assert ok.returncode == 0


def test_the_ca_key_never_reaches_the_certificate_folder(tmp_path: Path) -> None:
    ca, out = tmp_path / 'ca', tmp_path / 'tls'
    ca.mkdir()
    out.mkdir()
    assert _ca_run(ca, out, '192.0.2.20').returncode == 0
    assert sorted(p.name for p in out.iterdir()) == ['fullchain.pem', 'privkey.pem']
