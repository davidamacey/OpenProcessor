"""The one place a script gets the person's API key and the header that carries it.

Every script that calls the API reads the key here: the `--api-key` flag, else `OP_API_KEY`. The key is
sent as `Authorization: Bearer <key>` (chapter 13, `INTERFACE.md` section 6). It is never stored, printed
or put in a URL: `ApiKey` has a redacting `repr` and `str`, and only `reveal()` returns the secret.

A key is not attached to a plain `http://` address that is not loopback (it would cross the LAN in clear)
unless the script was given `--allow-insecure-http`.
"""

from __future__ import annotations

import ipaddress
import os
import sys
from typing import TYPE_CHECKING
from urllib.parse import urlsplit


if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping

ENV_KEY = 'OP_API_KEY'
FLAG_KEY = '--api-key'
FLAG_INSECURE = '--allow-insecure-http'
EXIT_USAGE = 2


class ApiKeyError(SystemExit):
    """No key was given, or the address is not safe for one: the script stops with this message.

    The exit status is 2, and ``SystemExit`` prints its argument only when that argument is the status, so
    the message goes to stderr here; without that the script exited 2 with nothing on the screen."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = EXIT_USAGE
        print(message, file=sys.stderr)


class ApiKey:
    """A key that prints as `ApiKey(***)` in every repr, str, log line and traceback."""

    __slots__ = ('_secret',)

    def __init__(self, secret: str) -> None:
        self._secret = secret

    def reveal(self) -> str:
        return self._secret

    def __repr__(self) -> str:
        return 'ApiKey(***)'

    __str__ = __repr__


def add_api_key_argument(parser: argparse.ArgumentParser) -> None:
    """Add `--api-key` and `--allow-insecure-http` to a script's parser."""
    parser.add_argument(
        FLAG_KEY,
        default=None,
        help=f'the API key of the person running the script (default: ${ENV_KEY}); prefer the variable, '
        'a flag shows in the process list',
    )
    parser.add_argument(
        FLAG_INSECURE,
        action='store_true',
        help='send the key to a plain http:// address that is not this machine',
    )


def api_key(
    args: argparse.Namespace | None = None, environ: Mapping[str, str] | None = None
) -> ApiKey:
    """The flag's key, else `OP_API_KEY`; a clear error naming both when neither is set."""
    env = os.environ if environ is None else environ
    raw = (getattr(args, 'api_key', None) or env.get(ENV_KEY) or '').strip()
    if not raw:
        msg = f'no API key: pass {FLAG_KEY} or set {ENV_KEY}'
        raise ApiKeyError(msg)
    return ApiKey(raw)


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def auth_headers(
    key: ApiKey, base_url: str, *, allow_insecure_http: bool = False
) -> dict[str, str]:
    """`Authorization: Bearer <key>` for a call to `base_url`; refused for a LAN `http://` address."""
    parts = urlsplit(base_url)
    plain = parts.scheme == 'http'
    if plain and not _is_loopback(parts.hostname or '') and not allow_insecure_http:
        msg = (
            f'refusing to send the API key over plain http to {parts.hostname}: use https, or pass '
            f'{FLAG_INSECURE}'
        )
        raise ApiKeyError(msg)
    return {'Authorization': f'Bearer {key.reveal()}'}


def headers_for(
    base_url: str,
    args: argparse.Namespace | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The header of a script's client: the key from `args` or the environment, checked against `base_url`."""
    return auth_headers(
        api_key(args, environ),
        base_url,
        allow_insecure_http=bool(getattr(args, 'allow_insecure_http', False)),
    )
