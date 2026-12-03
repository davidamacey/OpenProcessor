"""Settings of accounts and sign-in (chapter 13 INTERFACE section 13), read from the environment.

``OP_PUBLIC_URL`` is the address people use. Its origin is the one origin CORS and the CSRF rule
accept besides the product's own loopback ports (``allowed_origins``); another page on
``localhost:9999`` is same-site, so a SameSite cookie would ride its requests: no loopback port is
allowed that ``OP_LOOPBACK_PORTS`` does not list. A server published beyond loopback without a
public URL is refused at start (``AccountSettings.from_env``).

The single sign-on client secret is read from the file ``OP_OIDC_CLIENT_SECRET_FILE`` names, never
from the environment.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

from argon2 import PasswordHasher

from src.config.env import EnvError, env_bool, env_int, env_optional_str, env_str
from src.domain.access import (
    PASSWORD_MIN_LENGTH_CEILING,
    PASSWORD_MIN_LENGTH_DEFAULT,
    PASSWORD_MIN_LENGTH_FLOOR,
)


PUBLIC_URL_VAR: Final = 'OP_PUBLIC_URL'
BIND_ADDRESS_VAR: Final = 'OP_BIND_ADDRESS'
PASSWORD_MIN_LENGTH_VAR: Final = 'OP_PASSWORD_MIN_LENGTH'
LOOPBACK_PORTS_VAR: Final = 'OP_LOOPBACK_PORTS'
EXTRA_ORIGINS_VAR: Final = 'OP_EXTRA_ORIGINS'
TRUSTED_PROXIES_VAR: Final = 'OP_TRUSTED_PROXIES'
DEFAULT_LOOPBACK_PORTS: Final[tuple[int, ...]] = (4603, 5184)
DEFAULT_OIDC_SCOPES: Final[tuple[str, ...]] = ('openid', 'email', 'profile')
DEFAULT_OIDC_SECRET_FILE: Final = '/run/secrets/oidc/client_secret'  # nosec B105  a path, not a secret
DEFAULT_OIDC_BUTTON_TEXT: Final = 'Sign in with single sign-on'
DEFAULT_OIDC_ADMIN_GROUP: Final = 'openprocessor-admin'
LOOPBACK_HOSTS: Final[tuple[str, ...]] = ('localhost', '127.0.0.1', '[::1]')
_SERVICE_NAME = re.compile(r'^[A-Za-z0-9]([A-Za-z0-9_.-]{0,62}[A-Za-z0-9])?$')
_DEFAULT_PORTS = {'http': 80, 'https': 443}


def origin_of(value: str, *, name: str) -> str:
    """The origin (``scheme://host[:port]``, lower case, default port left out) of an address.

    The address must be an origin: a scheme of ``http`` or ``https`` and a host, no user, path,
    query or fragment (a trailing slash is accepted).
    """
    parts = urlsplit(value.strip())
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise EnvError(name, value, 'must be an http:// or https:// address with a host')
    if (
        parts.username
        or parts.password
        or parts.path not in ('', '/')
        or parts.query
        or parts.fragment
    ):
        raise EnvError(name, value, 'must be an origin only: no user, path, query or fragment')
    try:
        port = parts.port
    except ValueError:
        raise EnvError(name, value, 'the port is not a number from 1 to 65535') from None
    host = parts.hostname
    if ':' in host:
        host = f'[{host}]'
    suffix = '' if port is None or port == _DEFAULT_PORTS[parts.scheme] else f':{port}'
    return f'{parts.scheme}://{host}{suffix}'


def _csv(name: str) -> tuple[str, ...]:
    return tuple(item for part in env_str(name).split(',') if (item := part.strip()))


def _loopback_ports() -> tuple[int, ...]:
    raw = _csv(LOOPBACK_PORTS_VAR)
    if not raw:
        return DEFAULT_LOOPBACK_PORTS
    ports: list[int] = []
    for item in raw:
        if not item.isdigit() or not 1 <= int(item) <= 65535:
            raise EnvError(
                LOOPBACK_PORTS_VAR, item, 'must be ports from 1 to 65535, comma separated'
            )
        ports.append(int(item))
    return tuple(dict.fromkeys(ports))


def _trusted_proxies() -> tuple[str, ...]:
    items = _csv(TRUSTED_PROXIES_VAR)
    for item in items:
        try:
            ipaddress.ip_network(item, strict=False)
        except ValueError:
            if not _SERVICE_NAME.match(item):
                raise EnvError(
                    TRUSTED_PROXIES_VAR, item, 'must be a CIDR range or a service name'
                ) from None
    return items


def _oidc_scopes() -> tuple[str, ...]:
    scopes = tuple(env_str('OP_OIDC_SCOPES', ' '.join(DEFAULT_OIDC_SCOPES)).split())
    if 'openid' not in scopes:
        raise EnvError('OP_OIDC_SCOPES', ' '.join(scopes), 'must include openid')
    return scopes


def is_loopback_address(address: str) -> bool:
    """Whether a bind address keeps a published port on this host (empty means the default,
    ``127.0.0.1``)."""
    host = address.strip().strip('[]')
    if not host or host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        raise EnvError(BIND_ADDRESS_VAR, address, 'must be an IP address') from None


@dataclass(frozen=True)
class AccountSettings:
    """Every setting of INTERFACE section 13, read once."""

    public_origin: str | None
    password_sign_in: bool
    oidc_issuer: str | None
    oidc_client_id: str | None
    oidc_client_secret_file: Path
    oidc_scopes: tuple[str, ...]
    oidc_role_claim: str | None
    oidc_quota_claim: str | None
    oidc_auto_create: bool
    oidc_button_text: str
    oidc_admin_group: str
    oidc_allow_http: bool
    loopback_ports: tuple[int, ...]
    extra_origins: tuple[str, ...]
    trusted_proxies: tuple[str, ...]
    password_min_length: int = PASSWORD_MIN_LENGTH_DEFAULT
    # Not read from the environment, so no deployment can weaken it: argon2-cffi's defaults (the
    # RFC 9106 low-memory profile). Tests build settings with ``argon2.profiles.CHEAPEST`` so a hash
    # does not hold 64 MiB under host load.
    password_hasher: PasswordHasher = field(default_factory=PasswordHasher)

    @classmethod
    def from_env(cls) -> AccountSettings:
        """Read the settings; refuse a public bind with no ``OP_PUBLIC_URL``."""
        public = env_optional_str(PUBLIC_URL_VAR)
        if public is None and not is_loopback_address(env_str(BIND_ADDRESS_VAR)):
            raise EnvError(
                PUBLIC_URL_VAR,
                '',
                f'must be set (the address people open, such as https://photos.example.test:5184) '
                f'when {BIND_ADDRESS_VAR} publishes ports beyond this host',
            )
        return cls(
            public_origin=None if public is None else origin_of(public, name=PUBLIC_URL_VAR),
            password_sign_in=env_bool('OP_PASSWORD_SIGN_IN', True),
            oidc_issuer=env_optional_str('OP_OIDC_ISSUER'),
            oidc_client_id=env_optional_str('OP_OIDC_CLIENT_ID'),
            oidc_client_secret_file=Path(
                env_str('OP_OIDC_CLIENT_SECRET_FILE', DEFAULT_OIDC_SECRET_FILE)
            ),
            oidc_scopes=_oidc_scopes(),
            oidc_role_claim=env_optional_str('OP_OIDC_ROLE_CLAIM'),
            oidc_quota_claim=env_optional_str('OP_OIDC_QUOTA_CLAIM'),
            oidc_auto_create=env_bool('OP_OIDC_AUTO_CREATE', True),
            oidc_button_text=env_str('OP_OIDC_BUTTON_TEXT', DEFAULT_OIDC_BUTTON_TEXT),
            oidc_admin_group=env_str('OP_OIDC_ADMIN_GROUP', DEFAULT_OIDC_ADMIN_GROUP),
            oidc_allow_http=env_bool('OP_OIDC_ALLOW_HTTP', False),
            loopback_ports=_loopback_ports(),
            extra_origins=tuple(
                origin_of(item, name=EXTRA_ORIGINS_VAR) for item in _csv(EXTRA_ORIGINS_VAR)
            ),
            trusted_proxies=_trusted_proxies(),
            password_min_length=env_int(
                PASSWORD_MIN_LENGTH_VAR,
                PASSWORD_MIN_LENGTH_DEFAULT,
                minimum=PASSWORD_MIN_LENGTH_FLOOR,
                maximum=PASSWORD_MIN_LENGTH_CEILING,
            ),
        )

    @property
    def oidc_enabled(self) -> bool:
        """Single sign-on is on when both the issuer and the client id are set."""
        return bool(self.oidc_issuer and self.oidc_client_id)

    def allowed_origins(self) -> tuple[str, ...]:
        """The origins CORS and the CSRF rule accept: the public one, the loopback names on each of
        the product's ports, and the extra ones. Never any other port."""
        loopback = (
            f'http://{host}:{port}' for port in self.loopback_ports for host in LOOPBACK_HOSTS
        )
        public = () if self.public_origin is None else (self.public_origin,)
        return tuple(dict.fromkeys((*public, *loopback, *self.extra_origins)))

    def oidc_client_secret(self) -> str:
        """The provider client secret, from its file (never the environment)."""
        try:
            secret = self.oidc_client_secret_file.read_text(encoding='utf-8').strip()
        except OSError as exc:
            raise EnvError(
                'OP_OIDC_CLIENT_SECRET_FILE',
                str(self.oidc_client_secret_file),
                f'unreadable: {exc.strerror}',
            ) from None
        if not secret:
            raise EnvError(
                'OP_OIDC_CLIENT_SECRET_FILE', str(self.oidc_client_secret_file), 'the file is empty'
            )
        return secret


@lru_cache(maxsize=1)
def account_settings() -> AccountSettings:
    """The settings of this process, read once (a test clears the cache)."""
    return AccountSettings.from_env()
