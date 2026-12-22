"""Fetching a calendar link (a secret ICS address) without letting it reach anything inside this deployment.

The address is a stranger's text and the API has no authentication, so the fetch is an SSRF door unless it is
closed. The one URL policy of the VLM endpoints decides (``vlm_url_policy``: this stack's own services by
name and by address, link-local, metadata and unspecified addresses); a calendar link is stricter, because
nothing legitimate lives on this host or its networks: the host must resolve to public addresses only
(``compute_locality`` answers ``external``). The DNS answer that passed is the address connected to
(``vlm_pinning.PinnedTransport``), so a name that changes between the check and the connect lands nowhere.
A redirect is followed by hand, at most :data:`MAX_REDIRECTS` times, and each target goes through the same
check (https://www.python-httpx.org/quickstart/#redirection-and-history, ``follow_redirects=False``).
https only. The body is read as a stream and cut off at :data:`MAX_BYTES`; the connection, a read and the whole
fetch have a timeout (https://www.python-httpx.org/advanced/timeouts/). The address is never logged and never
appears in an error.
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, Literal
from urllib.parse import urljoin, urlsplit

import httpx

from src.services.labeling.vlm_pinning import AddressPin, PinnedTransport
from src.services.labeling.vlm_url_policy import (
    UrlSyntaxError,
    compute_locality,
    parse_endpoint_url,
    resolve_addresses,
    strip_userinfo,
    url_denial,
)


MAX_BYTES: Final = 10 * 1024 * 1024
MAX_REDIRECTS: Final = 3
TIMEOUT: Final = httpx.Timeout(10.0, read=30.0)
TOTAL_SECONDS: Final = 60.0
REDIRECTS: Final = frozenset({301, 302, 303, 307, 308})
_UNSAFE_CHARS: Final = re.compile(r'[\s\x00-\x1f\x7f\\]')
FetchCode = Literal['calendar_url_denied', 'ics_unreachable', 'ics_too_large']


class FetchError(Exception):
    """The link cannot be fetched; ``code`` is the word the answer or ``last_error`` carries, ``why`` the
    reason alone when :func:`check_url` refused the address."""

    def __init__(self, code: FetchCode, message: str, why: str = '') -> None:
        super().__init__(message)
        self.code = code
        self.why = why


@dataclass(frozen=True)
class Fetched:
    """The answer of a link: ``body`` is ``None`` for ``304 Not Modified``; ``validator`` is the cache
    validator to send next time (``etag:<value>`` or ``lm:<value>``)."""

    body: bytes | None
    validator: str | None


@dataclass(frozen=True)
class Checked:
    url: str
    addresses: tuple[str, ...] | None
    """The vetted DNS answer to connect to; ``None`` for a literal address (nothing to re-resolve)."""


_fetching: ContextVar[bool] = ContextVar('ics_fetching', default=False)


class _HideAddress(logging.Filter):
    """``httpx`` logs ``GET <full url>`` at INFO for every request: the secret path of a link. While a calendar
    link is fetched (this task and what it calls) its records and ``httpcore``'s are dropped."""

    def filter(self, _record: logging.LogRecord) -> bool:
        return not _fetching.get()


for _name in ('httpx', 'httpcore'):
    logging.getLogger(_name).addFilter(_HideAddress())


def _denied(why: str) -> FetchError:
    return FetchError('calendar_url_denied', f'this link cannot be used: {why}', why)


def _all_public(probe: str, addresses: tuple[str, ...] | None) -> bool:
    """Every address, one by one: a name that answers a public and a private address is ``external`` as a
    whole, and the connection may be made to either."""
    if addresses is None:
        return compute_locality(probe) == 'external'
    return all(compute_locality(probe, addresses=[a]) == 'external' for a in addresses)


def check_url(url: str) -> Checked:
    """Judge a link: https, no credentials, and a host that resolves to public addresses only. Blocking (it
    resolves the name): call it from a thread.

    Raises:
        FetchError: ``calendar_url_denied`` for a link that is not acceptable or points inside; ``ics_unreachable``
            when the name does not resolve.
    """
    text = url.strip()
    if text.lower().startswith('webcal://'):
        text = 'https://' + text[len('webcal://') :]
    if not text or _UNSAFE_CHARS.search(text):
        raise _denied('it is not a plain web address')
    parts = urlsplit(text)
    if parts.scheme != 'https':
        raise _denied('it must be an https address (nothing secret is sent over plain http)')
    if '@' in parts.netloc:
        raise _denied('it must not carry a user name or password')
    probe = strip_userinfo(text)
    try:
        parse_endpoint_url(probe)
    except UrlSyntaxError as exc:
        raise _denied('it is not a valid web address') from exc
    addresses = resolve_addresses(probe)
    if url_denial(probe, addresses=addresses) is not None:
        raise _denied('it points at a service of this deployment or a reserved address')
    if addresses is not None and not addresses:
        why = 'its name does not resolve'
        raise FetchError('ics_unreachable', 'the name in this link does not resolve', why)
    if not _all_public(probe, addresses):
        raise _denied('it points at this machine or a private network')
    return Checked(text, addresses)


def _transport_for(host: str, checked: Checked) -> httpx.AsyncBaseTransport | None:
    if checked.addresses is None:
        return None
    return PinnedTransport(AddressPin(host, checked.addresses))


def _conditions(validator: str | None) -> dict[str, str]:
    if validator is None:
        return {}
    kind, _, value = validator.partition(':')
    if kind == 'etag':
        return {'If-None-Match': value}
    if kind == 'lm':
        return {'If-Modified-Since': value}
    return {}


def _validator_of(response: httpx.Response) -> str | None:
    if (etag := response.headers.get('etag')) is not None:
        return f'etag:{etag}'
    if (modified := response.headers.get('last-modified')) is not None:
        return f'lm:{modified}'
    return None


async def _body(response: httpx.Response) -> bytes:
    declared = response.headers.get('content-length')
    if declared is not None and declared.isdigit() and int(declared) > MAX_BYTES:
        raise FetchError('ics_too_large', 'the calendar at this link is too large')
    chunks: list[bytes] = []
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > MAX_BYTES:
            raise FetchError('ics_too_large', 'the calendar at this link is too large')
        chunks.append(chunk)
    return b''.join(chunks)


async def _hop(url: str, validator: str | None) -> Fetched | str:
    """One request: the answer, or the next address of a redirect."""
    checked = await asyncio.to_thread(check_url, url)
    host = urlsplit(checked.url).hostname or ''
    async with httpx.AsyncClient(
        transport=_transport_for(host, checked),
        follow_redirects=False,
        timeout=TIMEOUT,
        trust_env=False,
        headers={'Accept': 'text/calendar, text/plain;q=0.5', **_conditions(validator)},
    ) as client:
        try:
            async with client.stream('GET', checked.url) as response:
                if response.status_code == 304:
                    return Fetched(None, validator)
                if response.status_code in REDIRECTS:
                    target = response.headers.get('location')
                    if not target:
                        raise FetchError('ics_unreachable', 'the link redirected nowhere')
                    return str(urljoin(checked.url, target))
                if response.status_code != 200:
                    raise FetchError('ics_unreachable', f'the link answered {response.status_code}')
                return Fetched(await _body(response), _validator_of(response))
        except httpx.HTTPError as exc:
            kind = type(exc).__name__
            raise FetchError('ics_unreachable', f'the link could not be reached ({kind})') from exc


async def fetch(url: str, validator: str | None = None) -> Fetched:
    """The calendar at ``url``, or ``Fetched(None, validator)`` when it has not changed since ``validator``.

    Raises:
        FetchError: the link is refused, cannot be reached, answers an error or is too large.
    """
    token = _fetching.set(True)
    try:
        return await _follow(url, validator)
    finally:
        _fetching.reset(token)


async def _follow(url: str, validator: str | None) -> Fetched:
    try:
        async with asyncio.timeout(TOTAL_SECONDS):
            current = url
            for _ in range(MAX_REDIRECTS + 1):
                answer = await _hop(current, validator)
                if isinstance(answer, Fetched):
                    return answer
                current = answer
    except TimeoutError as exc:
        raise FetchError('ics_unreachable', 'the link took too long to answer') from exc
    raise FetchError('ics_unreachable', 'the link redirected too many times')
