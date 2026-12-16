"""The OpenID Connect provider as a protocol peer: its settings, its keys, the code exchange and the ID token check.

This module knows nothing about people or sessions (``oidc.py`` decides those). It is the one place a
request to the provider is made, so it is the one module the outbound registry names
(``src/domain/outbound.py``).

Libraries and the pages they were read from (the versions are pinned in ``requirements.txt``):

* Authlib 1.9.10 ``AsyncOAuth2Client`` (https://docs.authlib.org/en/stable/oauth2/client/http/httpx.html) makes
  the authorization URL with PKCE S256 and the code exchange. It is built on ``httpx2`` and carries the
  timeouts; its ``create_authorization_url`` and ``fetch_token`` are read from the installed source where the
  page is silent (RN13, ``docs/research/accounts_libraries.md`` section 4).
* joserfc 1.8.0 (https://jose.authlib.org/en/guide/jwt/) decodes the ID token with an explicit allow-list of
  algorithms (never ``none`` or ``HS*``) and validates the claims with ``JWTClaimsRegistry``. joserfc has no
  HTTP client, so the key set is fetched here with the same client and loaded with ``KeySet.import_key_set``.
* OpenID Connect Core 1.0 section 3.1.3.7 (https://openid.net/specs/openid-connect-core-1_0.html#IDTokenValidation):
  ``iss`` equals the configured issuer, ``aud`` lists the client id (and ``azp`` is the client id when the
  token has several audiences or an ``azp``), the signature is checked against the provider's keys, ``exp``
  is in the future, ``iat`` is not, and ``nonce`` is the one sent. ``at_hash`` is not checked: the access
  token is never used (Core section 3.1.3.8 makes the check optional). OpenID Connect Discovery 1.0
  section 4.3 requires the document's ``issuer`` to equal the issuer the document was fetched for.

A failure of any kind is a :class:`ProviderError` carrying a short reason that is safe to log (it never
holds a token, a code or a claim).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import anyio
import httpx2
from authlib.common.urls import add_params_to_uri
from authlib.integrations.base_client import OAuthError
from authlib.integrations.httpx_client import AsyncOAuth2Client
from joserfc import jwt
from joserfc.errors import InvalidKeyIdError, JoseError
from joserfc.jwk import KeySet
from joserfc.jwt import JWTClaimsRegistry


logger = logging.getLogger(__name__)

TOTAL_TIMEOUT: Final = 10.0
"""Seconds one call to the provider (discovery, keys and the token call together) may take."""
MAX_BODY_BYTES: Final = 1 << 20
"""A discovery document or key set larger than this is refused."""
METADATA_TTL: Final = 3600.0
KEYS_TTL: Final = 3600.0
KEYS_REFETCH_COOLDOWN: Final = 60.0
"""An unknown key id refetches the key set, but never twice within this many seconds."""
LEEWAY: Final = 60
"""Seconds of clock difference tolerated on ``exp`` and ``iat``."""
ALGORITHMS: Final = ('RS256', 'ES256', 'EdDSA')
"""The signature algorithms an ID token may use. Never ``none``, never ``HS*``: a key set holds public keys."""
MAX_SUBJECT_LENGTH: Final = 255
"""OpenID Connect Core section 2: ``sub`` is at most 255 ASCII characters."""
BASIC: Final = 'client_secret_basic'
POST: Final = 'client_secret_post'


class ProviderError(Exception):
    """The provider could not be reached, answered wrongly, or sent a token that does not hold."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """What the sign-in needs to talk to one provider."""

    issuer: str
    client_id: str
    client_secret: str
    scopes: tuple[str, ...]
    settings_revision: int
    """The revision of the server settings this was built from: the cache below keys on it. Required: a default
    would equal the revision of "no row" and a caller that forgot it would share that cache slot."""
    allow_http: bool = False


@dataclass(frozen=True, slots=True)
class Metadata:
    """The fields of the discovery document this server uses."""

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    end_session_endpoint: str | None
    auth_method: str


@dataclass(slots=True)
class _Entry:
    metadata: Metadata | None = None
    metadata_at: float = 0.0
    keys: KeySet | None = None
    keys_at: float = 0.0


_CACHE: Final[dict[tuple[int, str], _Entry]] = {}
"""Per settings revision and issuer, in this process: the document for an hour and the key set for an hour. A
changed setting is a new revision, so an old document, key set or the rules it was checked under (``allow_http``)
are never used after a change, and the entries of older revisions are dropped."""
_clock = time.monotonic


def _entry(config: ProviderConfig) -> _Entry:
    key = (config.settings_revision, config.issuer)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = _Entry()
    return _CACHE[key]


def clear_cache() -> None:
    """Forget every document and key set (tests only: a changed setting is a new revision and so a new entry)."""
    _CACHE.clear()


def _http_options() -> dict[str, Any]:
    """Extra arguments of the client; a test replaces this with a mock transport."""
    return {}


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def transport_allowed(url: str, *, allow_http: bool) -> bool:
    """Whether a provider address may be used: ``https``, or ``http`` on this host or when the owner allowed it."""
    parts = urlsplit(url)
    if not parts.hostname or parts.username or parts.password:
        return False
    if parts.scheme == 'https':
        return True
    return parts.scheme == 'http' and (allow_http or _is_loopback(parts.hostname))


def _client(
    config: ProviderConfig, *, redirect_uri: str | None = None, auth_method: str = BASIC
) -> AsyncOAuth2Client:
    return AsyncOAuth2Client(
        client_id=config.client_id,
        client_secret=config.client_secret,
        scope=' '.join(config.scopes),
        redirect_uri=redirect_uri,
        code_challenge_method='S256',
        token_endpoint_auth_method=auth_method,
        timeout=httpx2.Timeout(TOTAL_TIMEOUT),
        **_http_options(),
    )


async def _get_json(client: AsyncOAuth2Client, url: str) -> dict[str, Any]:
    async with client.stream(
        'GET', url, withhold_token=True, headers={'accept': 'application/json'}
    ) as response:
        if response.status_code != 200:
            msg = f'status {response.status_code}'
            raise ProviderError(msg)
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body.extend(chunk)
            if len(body) > MAX_BODY_BYTES:
                raise ProviderError('document too large')
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ProviderError('document is not an object')
    return data


def _required_endpoint(document: dict[str, Any], name: str, config: ProviderConfig) -> str:
    value = document.get(name)
    if not isinstance(value, str) or not transport_allowed(value, allow_http=config.allow_http):
        msg = f'{name} is missing or not https'
        raise ProviderError(msg)
    return value


def _optional_endpoint(document: dict[str, Any], name: str, config: ProviderConfig) -> str | None:
    return None if document.get(name) is None else _required_endpoint(document, name, config)


def _metadata_from(document: dict[str, Any], config: ProviderConfig) -> Metadata:
    # Discovery 1.0 section 4.3 and ASVS 10.5.3: the document must name the issuer it was fetched for.
    if document.get('issuer') != config.issuer:
        raise ProviderError('issuer mismatch')
    methods = document.get('code_challenge_methods_supported')
    if methods is not None and 'S256' not in methods:
        raise ProviderError('no PKCE S256')
    offered = document.get('token_endpoint_auth_methods_supported')
    if offered is None or BASIC in offered:
        auth_method = BASIC
    elif POST in offered:
        auth_method = POST
    else:
        raise ProviderError('no usable client authentication')
    return Metadata(
        issuer=config.issuer,
        authorization_endpoint=_required_endpoint(document, 'authorization_endpoint', config),
        token_endpoint=_required_endpoint(document, 'token_endpoint', config),
        jwks_uri=_required_endpoint(document, 'jwks_uri', config),
        end_session_endpoint=_optional_endpoint(document, 'end_session_endpoint', config),
        auth_method=auth_method,
    )


async def _metadata(client: AsyncOAuth2Client, config: ProviderConfig) -> Metadata:
    entry = _entry(config)
    if entry.metadata is not None and _clock() - entry.metadata_at < METADATA_TTL:
        return entry.metadata
    url = config.issuer.rstrip('/') + '/.well-known/openid-configuration'
    if not transport_allowed(url, allow_http=config.allow_http):
        raise ProviderError('issuer is not https')
    entry.metadata = _metadata_from(await _get_json(client, url), config)
    entry.metadata_at = _clock()
    return entry.metadata


async def _key_set(
    client: AsyncOAuth2Client, config: ProviderConfig, metadata: Metadata, *, refetch: bool
) -> KeySet:
    entry = _entry(config)
    age = _clock() - entry.keys_at
    if entry.keys is not None and not refetch and age < KEYS_TTL:
        return entry.keys
    if entry.keys is not None and refetch and age < KEYS_REFETCH_COOLDOWN:
        raise ProviderError('key set fetched a moment ago')
    document = await _get_json(client, metadata.jwks_uri)
    # The document is the provider's JWK Set (RFC 7517 section 5, the ``keys`` member); joserfc takes a KeySetSerialization.
    entry.keys = KeySet.import_key_set({'keys': document['keys']})
    entry.keys_at = _clock()
    return entry.keys


def check_claims(
    claims: dict[str, Any], *, issuer: str, client_id: str, nonce: str, now: int
) -> None:
    """OpenID Connect Core section 3.1.3.7 for the claims of a token whose signature already held."""
    JWTClaimsRegistry(
        now=lambda: now,
        leeway=LEEWAY,
        iss={'essential': True, 'value': issuer},
        aud={'essential': True, 'value': client_id},
        exp={'essential': True},
        iat={'essential': True},
        sub={'essential': True},
        nonce={'essential': True, 'value': nonce},
    ).validate(claims)
    audience = claims['aud']
    authorised_party = claims.get('azp')
    if authorised_party is not None and authorised_party != client_id:
        raise ProviderError('azp is another client')
    if isinstance(audience, list) and len(audience) > 1 and authorised_party != client_id:
        raise ProviderError('several audiences and no azp')
    subject = claims['sub']
    if not isinstance(subject, str) or len(subject) > MAX_SUBJECT_LENGTH:
        raise ProviderError('sub is not a short string')


def _decode(id_token: str, keys: KeySet) -> dict[str, Any]:
    return dict(jwt.decode(id_token, keys, algorithms=list(ALGORITHMS)).claims)


async def _verified_claims(
    client: AsyncOAuth2Client,
    config: ProviderConfig,
    metadata: Metadata,
    id_token: str,
    nonce: str,
    now: int,
) -> dict[str, Any]:
    keys = await _key_set(client, config, metadata, refetch=False)
    try:
        claims = _decode(id_token, keys)
    except InvalidKeyIdError:
        claims = _decode(id_token, await _key_set(client, config, metadata, refetch=True))
    check_claims(claims, issuer=config.issuer, client_id=config.client_id, nonce=nonce, now=now)
    return claims


async def authorization_url(
    config: ProviderConfig,
    *,
    redirect_uri: str,
    state: str,
    nonce: str,
    code_verifier: str,
    confirm: bool = False,
) -> str:
    """The address of the provider's sign-in page for this flow (PKCE S256). ``confirm`` asks it to
    authenticate the person again (``prompt=login``, ``max_age=0``; Core section 3.1.2.1)."""
    try:
        with anyio.fail_after(TOTAL_TIMEOUT):
            async with _client(config, redirect_uri=redirect_uri) as client:
                metadata = await _metadata(client, config)
                extra: dict[str, Any] = {'prompt': 'login', 'max_age': 0} if confirm else {}
                url, _state = client.create_authorization_url(
                    metadata.authorization_endpoint,
                    state=state,
                    code_verifier=code_verifier,
                    nonce=nonce,
                    **extra,
                )
                return str(url)
    except (httpx2.HTTPError, TimeoutError, ValueError, JoseError) as exc:
        raise _failed('authorization', exc) from None


async def verify_discovery(config: ProviderConfig) -> None:
    """One fresh, bounded fetch of the provider's discovery document (never from the cache): the issuer is
    reachable under the transport rule and the document names every endpoint this server uses.
    :class:`ProviderError` when it does not hold; the answer is not kept."""
    url = config.issuer.rstrip('/') + '/.well-known/openid-configuration'
    if not transport_allowed(url, allow_http=config.allow_http):
        raise ProviderError('issuer is not https')
    try:
        with anyio.fail_after(TOTAL_TIMEOUT):
            async with _client(config) as client:
                _metadata_from(await _get_json(client, url), config)
    except (httpx2.HTTPError, TimeoutError, ValueError, JoseError) as exc:
        raise _failed('discovery', exc) from None


def _failed(step: str, exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    logger.warning('oidc_provider_failed step=%s error=%s', step, type(exc).__name__)
    return ProviderError(f'{step} failed')


async def exchange(
    config: ProviderConfig,
    *,
    redirect_uri: str,
    code: str,
    code_verifier: str,
    nonce: str,
    now: int,
) -> dict[str, Any]:
    """Trade the code for tokens and answer the verified claims of the ID token."""
    try:
        with anyio.fail_after(TOTAL_TIMEOUT):
            async with _client(config, redirect_uri=redirect_uri) as plain:
                metadata = await _metadata(plain, config)
            async with _client(
                config, redirect_uri=redirect_uri, auth_method=metadata.auth_method
            ) as client:
                token = await client.fetch_token(
                    metadata.token_endpoint,
                    code=code,
                    code_verifier=code_verifier,
                    grant_type='authorization_code',
                )
                id_token = token.get('id_token')
                if not isinstance(id_token, str):
                    raise ProviderError('no ID token')
                return await _verified_claims(client, config, metadata, id_token, nonce, now)
    except (httpx2.HTTPError, OAuthError, TimeoutError, ValueError, JoseError) as exc:
        raise _failed('exchange', exc) from None


async def end_session_url(config: ProviderConfig, *, post_logout_redirect_uri: str) -> str | None:
    """The provider's end-session address for RP-Initiated Logout 1.0, or ``None`` when it has none.

    It carries ``client_id`` and ``post_logout_redirect_uri`` and no ``id_token_hint`` (the hint is
    RECOMMENDED; keeping the ID token is not worth a second secret in the database)."""
    try:
        with anyio.fail_after(TOTAL_TIMEOUT):
            async with _client(config) as client:
                metadata = await _metadata(client, config)
    except (httpx2.HTTPError, TimeoutError, ValueError) as exc:
        raise _failed('logout', exc) from None
    if metadata.end_session_endpoint is None:
        return None
    return str(
        add_params_to_uri(
            metadata.end_session_endpoint,
            {'client_id': config.client_id, 'post_logout_redirect_uri': post_logout_redirect_uri},
        )
    )
