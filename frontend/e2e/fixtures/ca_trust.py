"""Make the live browser trust the install's own certificate, verified against its own authority.

The round exports `SSL_CERT_FILE` (the public certificate of the install's authority,
`secrets/tls-ca/ca.pem`). Python's ssl and Node read it; Chromium does not, so a page on the install's
https address stops at `ERR_CERT_AUTHORITY_INVALID`. Chromium's switch
`--ignore-certificate-errors-spki-list` takes the base64 SHA-256 of the public key (SPKI) of a
certificate and accepts a connection whose server certificate has that key. It does not match the key
of an authority that is not in the trust store (measured here: pinning the CA key still fails), so the
pin is the key of the server certificate, fetched with `openssl s_client` and accepted only if it
chains to the named authority for the host. That trusts exactly that server key; Playwright's
`ignore_https_errors=True` ("Whether to ignore HTTPS errors when sending network requests") would
trust any site. A per-run NSS database would need `certutil`, which the host does not have.
"""

from __future__ import annotations

import base64
import hashlib
import subprocess
import urllib.parse
from collections.abc import Mapping
from pathlib import Path


CA_VARIABLE = 'SSL_CERT_FILE'
SWITCH = '--ignore-certificate-errors-spki-list'


def spki_pin(public_key_pem: bytes) -> str:
    """Base64 SHA-256 of a PEM public key's DER form (its SPKI), the form Chromium's switch reads."""
    der = subprocess.run(
        ['openssl', 'pkey', '-pubin', '-outform', 'der'],
        input=public_key_pem,
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout
    return base64.b64encode(hashlib.sha256(der).digest()).decode('ascii')


def verified_server_key(ca_pem: Path, host: str, port: int) -> bytes:
    """The PEM public key of the certificate `host:port` serves, if it chains to `ca_pem` and names
    `host` (`openssl s_client` exits non-zero on a failed verification)."""
    hello = subprocess.run(
        [
            'openssl',
            's_client',
            '-connect',
            f'{host}:{port}',
            '-servername',
            host,
            '-CAfile',
            str(ca_pem),
            '-verify_return_error',
            '-verify_hostname',
            host,
        ],
        input=b'',
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout
    return subprocess.run(
        ['openssl', 'x509', '-noout', '-pubkey'],
        input=hello,
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout


def chromium_trust_args(environ: Mapping[str, str], live_url: str) -> list[str]:
    """The launch args that trust the server of an https `live_url` when `SSL_CERT_FILE` names its
    authority; none for http or when the variable is unset."""
    ca = environ.get(CA_VARIABLE, '').strip()
    parts = urllib.parse.urlsplit(live_url)
    if not ca or parts.scheme != 'https' or parts.hostname is None:
        return []
    key = verified_server_key(Path(ca), parts.hostname, parts.port or 443)
    return [f'{SWITCH}={spki_pin(key)}']
