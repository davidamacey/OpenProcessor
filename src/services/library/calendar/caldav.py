"""The CalDAV side of a calendar account: a guarded connection, a server's calendars, one calendar's entries.

The protocol is the ``caldav`` package's (https://caldav.readthedocs.io/, pinned to the niquests-free alpha, see
``requirements.txt``): ``DAVClient`` finds the principal and its calendar home, lists the calendars and reads their
entries; ``Calendar.get_objects_by_sync_token`` is the ``sync-collection`` report of RFC 6578. Nothing of the protocol
is written here. This module adds what a deployment with no login needs around it:

* **Address rule.** The server address is a stranger's text, and so is every address a server sends back (a
  redirect, a calendar home on another host). ``DAVClient.session`` is a ``requests`` session, so a ``requests``
  adapter mounted on it runs the calendar-link rule (``ics_fetch.check_url``: https only, no credentials in the
  address, public addresses only) on every request, redirects included. Redirects of the session are capped, the
  system's proxy variables are ignored, every request has a timeout and an answer that declares more than
  :data:`MAX_RESPONSE_BYTES` is refused. A DNS answer is checked at the request, not pinned to the connection: a name
  that changes between the check and the connect is not caught (the link fetch of ``ics_fetch`` pins; ``requests``
  has no public hook for it).
* **No discovery by DNS.** ``enable_rfc6764=False``: the address is used as given, never looked up by SRV record.
* **Secrets.** The password is held in a :class:`Credentials` whose ``repr`` hides it; an error carries a word, never
  text of the server, the address or the user name.

Everything here blocks: an async caller runs it in a thread.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

from caldav.collection import Calendar as DavCalendar
from caldav.davclient import DAVClient
from caldav.lib import error as dav_error, http_sync
from icalendar import Calendar
from lxml import etree
from requests import exceptions as request_errors
from requests.adapters import HTTPAdapter

from src.domain.calendar_remote import RemoteCalendar
from src.services.library.calendar import ics_fetch


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from requests import PreparedRequest, Response

TIMEOUT_SECONDS: Final = 20
MAX_REDIRECTS: Final = 3
MAX_RESPONSE_BYTES: Final = 4 * ics_fetch.MAX_BYTES
MAX_CALENDARS: Final = 50
ADDRESS_RULE: Final = 'A CalDAV server needs a public https address.'
DavCode = Literal[
    'caldav_auth_failed',
    'caldav_unreachable',
    'caldav_refused',
    'calendar_url_denied',
]
FAILURES: Final = (
    dav_error.DAVError,
    request_errors.RequestException,
    etree.LxmlError,
    ValueError,
    AttributeError,
)
"""What the client raises for a server that refuses, does not answer or answers what is not DAV. The parser
of ``caldav`` raises ``AttributeError`` for a reply that is not a multistatus (a redirect it did not follow)."""


class DavError(Exception):
    """A CalDAV call failed; ``code`` is the word the answer or ``last_error`` carries."""

    def __init__(self, code: DavCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Credentials:
    """Where and as whom to connect. Sealed as one JSON text (:meth:`to_secret`); the password never prints."""

    server_url: str
    username: str
    password: str = field(repr=False)

    def to_secret(self) -> str:
        return json.dumps(
            {'server_url': self.server_url, 'username': self.username, 'password': self.password}
        )

    @classmethod
    def from_secret(cls, text: str) -> Credentials:
        """The credentials of a sealed text.

        Raises:
            ValueError: the text is not what :meth:`to_secret` made.
        """
        try:
            found = json.loads(text)
            return cls(str(found['server_url']), str(found['username']), str(found['password']))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError('the stored connection is unreadable') from exc


@dataclass(frozen=True)
class Pulled:
    """What one pass over a calendar found. ``unchanged`` says the server holds nothing new since the sync token
    (``texts`` is then empty); ``sync_token`` is the token to keep, or ``None`` for a server with no incremental
    report (every pass is then a full read)."""

    sync_token: str | None
    unchanged: bool
    texts: list[str]


class GuardedAdapter(HTTPAdapter):
    """A ``requests`` adapter that refuses an address the calendar-link rule refuses, before connecting."""

    def __init__(self) -> None:
        super().__init__(max_retries=0)
        self.denied: ics_fetch.FetchError | None = None

    def send(self, request: PreparedRequest, *args: Any, **kwargs: Any) -> Response:
        try:
            ics_fetch.check_url(request.url or '')
        except ics_fetch.FetchError as exc:
            self.denied = exc
            raise request_errors.ConnectionError('this address cannot be used') from None
        response = super().send(request, *args, **kwargs)
        declared = response.headers.get('content-length', '')
        if declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
            response.close()
            raise request_errors.ContentDecodingError('the answer is too large')
        return response


def _refused_address(exc: ics_fetch.FetchError) -> DavError:
    """The refusal of the address rule as a CalDAV one: a name that does not resolve is an unreachable server."""
    if exc.code == 'calendar_url_denied':
        return DavError(
            'calendar_url_denied', f'this address cannot be used: {exc.why}. {ADDRESS_RULE}'
        )
    return DavError(
        'caldav_unreachable', f'the server could not be reached: {exc.why}. {ADDRESS_RULE}'
    )


def _translate(exc: BaseException, guard: GuardedAdapter) -> DavError:
    if guard.denied is not None:
        return _refused_address(guard.denied)
    if isinstance(exc, dav_error.AuthorizationError):
        return DavError(
            'caldav_auth_failed', 'the server did not accept this user name and password'
        )
    if isinstance(exc, request_errors.RequestException | dav_error.RateLimitError):
        return DavError('caldav_unreachable', 'the server could not be reached')
    return DavError(
        'caldav_refused', 'the server answered something this reader does not understand'
    )


@contextmanager
def _connection(creds: Credentials) -> Iterator[tuple[DAVClient, GuardedAdapter]]:
    """A client whose every request goes through :class:`GuardedAdapter`; closed at the end.

    Raises:
        DavError: the server address is not one the address rule allows.
        RuntimeError: ``caldav`` runs on another HTTP library than ``requests`` (the guard would not hold).
    """
    if not http_sync.USE_REQUESTS:
        raise RuntimeError('caldav must run on requests: its adapter carries the address rule')
    try:
        ics_fetch.check_url(creds.server_url)
    except ics_fetch.FetchError as exc:
        raise _refused_address(exc) from None
    client = DAVClient(
        url=creds.server_url,
        username=creds.username,
        password=creds.password,
        auth_type='basic',
        timeout=TIMEOUT_SECONDS,
        enable_rfc6764=False,
        require_tls=True,
    )
    guard = GuardedAdapter()
    for prefix in ('https://', 'http://'):
        client.session.mount(prefix, guard)
    client.session.trust_env = False
    client.session.max_redirects = MAX_REDIRECTS
    try:
        yield client, guard
    finally:
        client.close()


def _calendar_title(found: Any) -> str:
    name = found.get_display_name()
    if isinstance(name, str) and name.strip():
        return name.strip()
    return str(found.url).rstrip('/').rsplit('/', 1)[-1] or 'Calendar'


def _holds_entries(found: Any) -> bool:
    """Whether the calendar takes entries of kind VEVENT (a list of tasks or reminders does not). A server that
    does not say is taken to."""
    try:
        return 'VEVENT' in [str(c).upper() for c in found.get_supported_components()]
    except FAILURES:
        return True


def list_calendars(creds: Credentials) -> list[RemoteCalendar]:
    """The calendars of the account at ``creds.server_url`` that hold entries, at most :data:`MAX_CALENDARS`.

    Raises:
        DavError: the address is refused, the server cannot be reached, refuses the password or does not
            speak CalDAV.
    """
    with _connection(creds) as (client, guard):
        try:
            found = client.get_calendars()
            made = [
                RemoteCalendar(str(c.url), _calendar_title(c), 'UTC', primary=False)
                for c in found
                if _holds_entries(c)
            ]
        except FAILURES as exc:
            raise _translate(exc, guard) from None
    if not made:
        raise DavError('caldav_refused', 'the server lists no calendar of entries for this user')
    return made[:MAX_CALENDARS]


def _new_changes(calendar: Any, sync_token: str | None) -> tuple[str | None, bool]:
    """``(token to keep, whether the server holds changes)``. A server with no ``sync-collection`` report answers
    ``(None, True)``; an expired token is asked again from the start."""
    try:
        got = calendar.get_objects_by_sync_token(sync_token=sync_token, disable_fallback=True)
    except dav_error.AuthorizationError:
        if sync_token is None:
            raise
        return _new_changes(calendar, None)
    except dav_error.DAVError:
        return None, True
    changed = sync_token is None or bool(got.objects) or bool(got.deleted_urls) or got.truncated
    return got.sync_token, changed


def pull(creds: Credentials, calendar_url: str, sync_token: str | None, *, force: bool) -> Pulled:
    """The entries of one calendar, as the ICS texts of its objects, when something changed since ``sync_token``
    (or ``force``: the window of expanded occurrences moved). Only the ``sync-collection`` report is asked first,
    which carries no entries; a full read follows only on a change.

    Raises:
        DavError: as :func:`list_calendars`.
    """
    with _connection(creds) as (client, guard):
        try:
            # a calendar may live on another host of the same service (iCloud's per-account hosts); the
            # client refuses to join an address of another host unless its root is moved there, as it does
            # itself when it lists calendars. Every request is still checked by the adapter.
            client.url = client.url.relocate(calendar_url)
            calendar = DavCalendar(client=client, url=calendar_url)
            token, changed = _new_changes(calendar, sync_token)
            if not changed and not force:
                return Pulled(token, True, [])
            entries = client.search_calendar(calendar, event=True)
            texts = [str(e.data) for e in entries if e.data is not None]
        except FAILURES as exc:
            raise _translate(exc, guard) from None
    return Pulled(token, False, texts)


def merge(texts: Sequence[str]) -> tuple[Calendar, int]:
    """One calendar holding the entries of many objects (each its own ``VCALENDAR``), and how many objects could
    not be read. A time zone defined by several objects is kept once."""
    merged = Calendar()
    merged.add('PRODID', '-//openprocessor//caldav//EN')
    merged.add('VERSION', '2.0')
    zones: set[str] = set()
    unreadable = 0
    for text in texts:
        try:
            read = Calendar.from_ical(text)
        except (ValueError, KeyError, IndexError):
            unreadable += 1
            continue
        if not isinstance(read, Calendar):
            unreadable += 1
            continue
        for part in read.subcomponents:
            if part.name == 'VTIMEZONE':
                zone = str(part.get('TZID', ''))
                if zone in zones:
                    continue
                zones.add(zone)
            elif part.name != 'VEVENT':
                continue
            merged.add_component(part)
    return merged, unreadable
