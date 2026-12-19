"""Chromium trusts the install's own authority through a pinned server key, not a blanket switch."""

from __future__ import annotations

import base64
import hashlib
import ssl
import subprocess
import threading
from typing import TYPE_CHECKING

import pytest
from fixtures import ca_trust


if TYPE_CHECKING:
    from pathlib import Path


def _openssl(*args: str, cwd: Path) -> None:
    subprocess.run(['openssl', *args], cwd=cwd, check=True, capture_output=True, timeout=60)


@pytest.fixture
def pki(tmp_path: Path) -> Path:
    _openssl('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', 'ca.key', '-out', 'ca.pem',
             '-subj', '/CN=test ca', '-days', '2', cwd=tmp_path)  # fmt: skip
    _openssl('req', '-newkey', 'rsa:2048', '-nodes', '-keyout', 'leaf.key', '-out', 'leaf.csr',
             '-subj', '/CN=localhost', cwd=tmp_path)  # fmt: skip
    (tmp_path / 'ext').write_text('subjectAltName=DNS:localhost\n')
    _openssl('x509', '-req', '-in', 'leaf.csr', '-CA', 'ca.pem', '-CAkey', 'ca.key',
             '-CAcreateserial', '-out', 'leaf.pem', '-days', '2', '-extfile', 'ext', cwd=tmp_path)  # fmt: skip
    return tmp_path


def _serve(pki: Path, certfile: str) -> tuple[ssl.SSLContext, int, threading.Thread]:
    import socket

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(pki / certfile, pki / 'leaf.key')
    sock = socket.create_server(('127.0.0.1', 0))
    sock.settimeout(20)

    def run() -> None:
        try:
            conn, _ = sock.accept()
            with ctx.wrap_socket(conn, server_side=True) as tls:
                tls.recv(1)
        except (OSError, ssl.SSLError):
            pass
        finally:
            sock.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return ctx, sock.getsockname()[1], thread


def test_the_launch_arg_pins_the_key_of_the_server_the_authority_signed(pki: Path) -> None:
    _, port, thread = _serve(pki, 'leaf.pem')
    args = ca_trust.chromium_trust_args(
        {'SSL_CERT_FILE': str(pki / 'ca.pem')}, f'https://localhost:{port}'
    )
    thread.join(timeout=25)
    key = subprocess.run(
        ['openssl', 'x509', '-in', str(pki / 'leaf.pem'), '-noout', '-pubkey'],
        check=True, capture_output=True, timeout=30,
    ).stdout  # fmt: skip
    der = subprocess.run(
        ['openssl', 'pkey', '-pubin', '-outform', 'der'],
        input=key, check=True, capture_output=True, timeout=30,
    ).stdout  # fmt: skip
    expected = base64.b64encode(hashlib.sha256(der).digest()).decode()
    assert args == [f'--ignore-certificate-errors-spki-list={expected}']


def test_a_server_the_authority_did_not_sign_is_refused(pki: Path, tmp_path_factory) -> None:
    other = tmp_path_factory.mktemp('other')
    _openssl('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', 'ca.key', '-out', 'ca.pem',
             '-subj', '/CN=other ca', '-days', '2', cwd=other)  # fmt: skip
    _, port, thread = _serve(pki, 'leaf.pem')
    with pytest.raises(subprocess.CalledProcessError):
        ca_trust.chromium_trust_args(
            {'SSL_CERT_FILE': str(other / 'ca.pem')}, f'https://localhost:{port}'
        )
    thread.join(timeout=25)


@pytest.mark.parametrize(
    ('environ', 'url'),
    [
        ({}, 'https://localhost:5484'),
        ({'SSL_CERT_FILE': ' '}, 'https://localhost:5484'),
        ({'SSL_CERT_FILE': '/x/ca.pem'}, 'http://localhost:5184'),
    ],
)
def test_nothing_is_trusted_without_a_named_authority_or_for_plain_http(
    environ: dict[str, str], url: str
) -> None:
    assert ca_trust.chromium_trust_args(environ, url) == []
