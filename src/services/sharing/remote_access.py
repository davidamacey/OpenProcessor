"""``GET /curation/server/remote_access``: can a share link be opened from outside the home network, and
if not, what is wrong.

Six checks (``RemoteCheckId``), each with its state, its label and one plain sentence, all served; the
frontend holds none. :func:`checks_of` is pure over :class:`Facts`; :func:`read_facts` gathers them.

Where each fact comes from: the address the API port is published on (``OP_BIND_ADDRESS``), the address
links are built from (``OP_PUBLIC_URL``), whether the page was reached over https (the scheme of the
request, set by Cropwright's nginx from the connection or from a proxy the operator trusts), and
whether a mail account is set (the email section of the server settings, which the route reads). Whether the public address is public is the same rule
that decides where a model endpoint lives (:func:`~src.services.labeling.vlm_url_policy.acompute_locality`).
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config.env import env_optional_str
from src.config.smtp import MailOff, mail_off_reason
from src.domain.share_words import PASSWORD_FILE_SENTENCE
from src.schemas.curation.sharing_account import RemoteAccess, RemoteAccessCheck
from src.services.labeling.vlm_url_policy import (
    Locality,
    UrlSyntaxError,
    acompute_locality,
    parse_endpoint_url,
)


if TYPE_CHECKING:
    from src.schemas.curation.admin_settings import EmailSettings
    from src.schemas.curation.sharing import RemoteCheckId, RemoteCheckState

BIND_ADDRESS_VAR: Final = 'OP_BIND_ADDRESS'
PUBLIC_URL_VAR: Final = 'OP_PUBLIC_URL'
DEFAULT_BIND_ADDRESS: Final = '127.0.0.1'
GUIDE_URL: Final = '/OpenProcessor/deployment/remote-access'

LINKS_READY_SENTENCE: Final = (
    'Links work for anyone who holds them, from wherever this address is reachable.'
)
LINKS_HOME_ONLY_SENTENCE: Final = (
    'Links are not ready to be opened from outside this network: fix the checks marked below.'
)

LABELS: Final[dict[RemoteCheckId, str]] = {
    'api_port_loopback': 'API port',
    'public_url': 'Public address',
    'public_url_scheme': 'Address is https',
    'https': 'This page over https',
    'mail_account': 'Mail account',
    'links_beyond_home': 'Links beyond the home network',
}

Host = Literal['loopback', 'other']


@dataclass(frozen=True)
class Facts:
    """Everything the checks are read from."""

    bind_address: str
    public_url: str | None
    public_locality: Locality | None
    """Where the host of ``public_url`` lives; ``None`` when it is unset or not an address."""
    request_https: bool
    mail_off: MailOff | None
    """Why no mail account can send, or ``None`` while one can."""


def host_of(address: str) -> Host | None:
    """``loopback`` for ``localhost`` or a loopback address, ``other`` for any other address or name,
    ``None`` for an empty one."""
    host = address.strip().strip('[]').lower()
    if not host:
        return None
    if host == 'localhost':
        return 'loopback'
    try:
        return 'loopback' if ipaddress.ip_address(host).is_loopback else 'other'
    except ValueError:
        return 'other'


def _scheme_and_host(public_url: str) -> tuple[str, Host] | None:
    try:
        parsed = parse_endpoint_url(public_url)
    except UrlSyntaxError:
        return None
    return parsed.scheme, host_of(parsed.host) or 'other'


def _check(check: RemoteCheckId, state: RemoteCheckState, sentence: str) -> RemoteAccessCheck:
    guide = None if state == 'ok' else GUIDE_URL
    return RemoteAccessCheck(
        check=check, state=state, label=LABELS[check], sentence=sentence, guide_url=guide
    )


def _api_port(facts: Facts) -> RemoteAccessCheck:
    where = host_of(facts.bind_address)
    if where == 'loopback':
        return _check(
            'api_port_loopback', 'ok', 'The API port can be reached from this computer only.'
        )
    if where is None:
        return _check(
            'api_port_loopback', 'unknown', 'The address the API port is published on is not set.'
        )
    return _check(
        'api_port_loopback',
        'warning',
        f'The API port is published on {facts.bind_address}. Never forward it to the internet: '
        'share through the address of the web page only.',
    )


def _public_url(facts: Facts) -> RemoteAccessCheck:
    if facts.public_url is None:
        return _check(
            'public_url',
            'warning',
            'No public address is set, so a share link cannot be made. Set it to the address '
            'people open in a browser.',
        )
    if _scheme_and_host(facts.public_url) is None:
        return _check(
            'public_url',
            'problem',
            'The public address is not a web address (an http:// or https:// address and a host, '
            'with no path).',
        )
    return _check('public_url', 'ok', 'Links are built from the public address that is set.')


def _scheme(facts: Facts) -> RemoteAccessCheck:
    parsed = None if facts.public_url is None else _scheme_and_host(facts.public_url)
    if parsed is None:
        return _check('public_url_scheme', 'unknown', 'There is no usable public address to read.')
    scheme, host = parsed
    if scheme == 'https':
        return _check('public_url_scheme', 'ok', 'The public address starts with https.')
    if host == 'loopback':
        return _check(
            'public_url_scheme',
            'warning',
            'The public address is on this computer only, so a link works here and nowhere else.',
        )
    return _check(
        'public_url_scheme',
        'problem',
        'The public address starts with http. A link made from it is refused: use https.',
    )


def _https(facts: Facts) -> RemoteAccessCheck:
    if facts.request_https:
        return _check('https', 'ok', 'You opened this page over https.')
    return _check(
        'https',
        'warning',
        'You opened this page over plain http. Put https in front of the web page '
        '(a certificate on it, or a proxy that has one).',
    )


def _mail(facts: Facts) -> RemoteAccessCheck:
    if facts.mail_off is None:
        return _check('mail_account', 'ok', 'A mail account is set: share emails can be sent.')
    if facts.mail_off == 'password_file':
        return _check('mail_account', 'warning', PASSWORD_FILE_SENTENCE)
    return _check(
        'mail_account',
        'warning',
        'No mail account is set. Share emails are not sent; links and shares still work.',
    )


def _beyond_home(facts: Facts) -> RemoteAccessCheck:
    parsed = None if facts.public_url is None else _scheme_and_host(facts.public_url)
    if parsed is None:
        return _check(
            'links_beyond_home',
            'warning',
            'Links cannot be opened away from home yet: there is no public address.',
        )
    scheme, _ = parsed
    if scheme != 'https':
        return _check(
            'links_beyond_home',
            'warning',
            'Links cannot be opened away from home until the public address starts with https.',
        )
    if facts.public_locality == 'external':
        return _check(
            'links_beyond_home',
            'ok',
            'The public address is reachable from the internet: a link works for anyone who holds it.',
        )
    if facts.public_locality in (None, 'unknown'):
        return _check(
            'links_beyond_home',
            'unknown',
            'The name of the public address does not resolve from this server, so it cannot be said '
            'whether it is reachable from the internet.',
        )
    return _check(
        'links_beyond_home',
        'warning',
        'The public address points to a private network or this computer: a link opens only for '
        'people on that network (or your VPN).',
    )


def checks_of(facts: Facts) -> RemoteAccess:
    """The six checks and whether links can be opened away from home."""
    checks = [
        _api_port(facts),
        _public_url(facts),
        _scheme(facts),
        _https(facts),
        _mail(facts),
        _beyond_home(facts),
    ]
    ready = next(c for c in checks if c.check == 'links_beyond_home').state == 'ok'
    return RemoteAccess(
        checks=checks,
        links_ready=ready,
        sentence=LINKS_READY_SENTENCE if ready else LINKS_HOME_ONLY_SENTENCE,
    )


async def read_facts(*, request_https: bool, email: EmailSettings) -> Facts:
    """Read the settings and ask where the public address lives (off the event loop). ``email`` is the email
    section of the server settings."""
    public_url = env_optional_str(PUBLIC_URL_VAR)
    locality: Locality | None = None
    if public_url is not None and _scheme_and_host(public_url) is not None:
        locality = await acompute_locality(public_url)
    return Facts(
        bind_address=env_optional_str(BIND_ADDRESS_VAR) or DEFAULT_BIND_ADDRESS,
        public_url=public_url,
        public_locality=locality,
        request_https=request_https,
        mail_off=mail_off_reason(email),
    )


async def remote_access(*, request_scheme: str, email: EmailSettings) -> RemoteAccess:
    """The answer of ``GET /curation/server/remote_access``."""
    return checks_of(await read_facts(request_https=request_scheme == 'https', email=email))
