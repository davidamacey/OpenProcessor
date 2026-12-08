"""A recorded CalDAV server for the calendar tests: no network is used.

``DavWorld`` replaces ``requests.adapters.HTTPAdapter.send``, the one door below the session, so the
``caldav`` package runs for real (principal discovery, calendar listing, the ``sync-collection`` and
``calendar-query`` reports, basic authentication) against answers the world builds, and the address
rule of ``GuardedAdapter`` runs for real in front of it (its ``super().send`` lands here). A request to
a host the world does not know fails the test. DNS is a table (``DNS``): the names a test can reach.
"""

from __future__ import annotations

import base64
import dataclasses
import io
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter

from src.services.labeling import vlm_url_policy


if TYPE_CHECKING:
    import pytest

PUBLIC = '93.184.216.34'
DNS = {
    'dav.example.org': [PUBLIC],
    'other.example.org': [PUBLIC],
    'inside.example.org': ['10.1.2.3'],
    'meta.example.org': ['169.254.169.254'],
    'mixed.example.org': [PUBLIC, '192.168.1.20'],
    'localhost': ['127.0.0.1'],
}
SERVER = 'https://dav.example.org/dav/'
USER = 'anna'
PASSWORD = 'APP-PASSWORD-CANARY-8K'
HOME = '/dav/calendars/anna/'
FAMILY = f'https://dav.example.org{HOME}family/'
REMINDERS = f'https://dav.example.org{HOME}reminders/'
_NS = (
    'xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav" '
    'xmlns:CS="http://calendarserver.org/ns/"'
)
_OK = 'HTTP/1.1 200 OK'


def ics(uid: str, summary: str, start: str = '20260613T190000Z', **lines: str) -> str:
    """One object of a calendar: a ``VCALENDAR`` with one ``VEVENT``; ``lines`` are added to the entry."""
    extra = ''.join(f'{k.upper().replace("_", "-")}:{v}\r\n' for k, v in lines.items())
    return (
        'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//test//EN\r\nBEGIN:VEVENT\r\n'
        f'UID:{uid}\r\nDTSTAMP:20260601T000000Z\r\nDTSTART:{start}\r\nDTEND:{start}\r\n'
        f'SUMMARY:{summary}\r\n{extra}END:VEVENT\r\nEND:VCALENDAR\r\n'
    )


@dataclasses.dataclass
class Call:
    method: str
    url: str
    depth: str | None
    body: str
    authorization: str | None


@dataclasses.dataclass
class DavCalendar:
    path: str
    name: str
    components: tuple[str, ...] = ('VEVENT',)
    objects: dict[str, str] = dataclasses.field(default_factory=dict)
    version: int = 1
    log: list[tuple[int, str, bool]] = dataclasses.field(default_factory=list)
    """``(version, object name, deleted)`` of every change, for the report since a token."""

    def put(self, name: str, text: str) -> None:
        self.version += 1
        self.objects[name] = text
        self.log.append((self.version, name, False))

    def delete(self, name: str) -> None:
        self.version += 1
        del self.objects[name]
        self.log.append((self.version, name, True))


def _multi(*responses: str, trailer: str = '') -> str:
    return (
        f'<?xml version="1.0"?><D:multistatus {_NS}>{"".join(responses)}{trailer}</D:multistatus>'
    )


def _response(href: str, prop: str = '', status: str = _OK) -> str:
    if not prop:
        return f'<D:response><D:href>{href}</D:href><D:status>{status}</D:status></D:response>'
    return (
        f'<D:response><D:href>{href}</D:href><D:propstat><D:prop>{prop}</D:prop>'
        f'<D:status>{status}</D:status></D:propstat></D:response>'
    )


class DavWorld:
    """One CalDAV server with a family calendar of entries and a list of reminders."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.user = USER
        self.password = PASSWORD
        self.sync_collection = True
        """False: the server answers ``501`` to the ``sync-collection`` report."""
        self.redirect_root: str | None = None
        """A ``301`` target for the root of the server."""
        self.home_href: str = HOME
        """The calendar home the principal names (a path, or an address on another host)."""
        self.unreachable = False
        self.declared_length: str | None = None
        """A ``Content-Length`` every answer claims."""
        self.family = DavCalendar(f'{HOME}family/', 'Family')
        self.reminders = DavCalendar(f'{HOME}reminders/', 'Reminders', ('VTODO',))
        self.calendars = [self.family, self.reminders]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> DavWorld:
        vlm_url_policy.reset_policy_caches()
        monkeypatch.setattr(vlm_url_policy, '_resolve', lambda host: list(DNS.get(host, [])))
        world = self

        def send(_adapter: Any, request: requests.PreparedRequest, **_kw: Any) -> requests.Response:
            return world.handle(request)

        monkeypatch.setattr(HTTPAdapter, 'send', send)
        return self

    def urls(self) -> list[str]:
        return [c.url for c in self.calls]

    # -- the server ----------------------------------------------------------------------------

    def handle(self, request: requests.PreparedRequest) -> requests.Response:
        body = request.body or b''
        text = body.decode() if isinstance(body, bytes) else str(body)
        call = Call(
            str(request.method),
            str(request.url),
            request.headers.get('Depth'),
            text,
            request.headers.get('Authorization'),
        )
        self.calls.append(call)
        if self.unreachable:
            raise requests.ConnectionError('the network is down')
        parts = urlsplit(call.url)
        if parts.hostname not in ('dav.example.org', 'other.example.org'):
            raise AssertionError(f'the test would have reached {call.method} {call.url}')
        if not self._allowed(call):
            return self._answer(
                request, 401, '', {'WWW-Authenticate': 'Basic realm="dav", charset="UTF-8"'}
            )
        if parts.path == '/dav/' and self.redirect_root:
            return self._answer(request, 301, '', {'Location': self.redirect_root})
        if call.method == 'PROPFIND':
            return self._propfind(request, parts.path, call)
        if call.method == 'REPORT':
            return self._report(request, parts.path, call)
        raise AssertionError(f'the test would have sent {call.method} {call.url}')

    def _allowed(self, call: Call) -> bool:
        if call.authorization is None:
            return False
        if not call.authorization.startswith('Basic '):
            return False
        sent = base64.b64decode(call.authorization.split(' ', 1)[1]).decode()
        return sent == f'{self.user}:{self.password}'

    def _answer(
        self, request: requests.PreparedRequest, status: int, body: str, headers: dict[str, str]
    ) -> requests.Response:
        made = requests.Response()
        made.status_code = status
        made._content = body.encode()
        made.raw = io.BytesIO(b'')
        made.headers.update({'Content-Type': 'application/xml; charset=utf-8', **headers})
        if self.declared_length is not None:
            made.headers['Content-Length'] = self.declared_length
        made.encoding = 'utf-8'
        made.url = str(request.url)
        made.request = request
        return made

    def _multi(self, request: requests.PreparedRequest, xml: str) -> requests.Response:
        return self._answer(request, 207, xml, {})

    def _propfind(
        self, request: requests.PreparedRequest, path: str, call: Call
    ) -> requests.Response:
        # every resource answers every property it has, asked or not: a client reads what it needs
        principal = '/dav/principals/anna/'
        if path in ('/dav/', '/'):
            prop = (
                f'<D:current-user-principal><D:href>{principal}</D:href></D:current-user-principal>'
            )
            return self._multi(request, _multi(_response(path, prop)))
        if path == principal:
            prop = (
                f'<C:calendar-home-set><D:href>{self.home_href}</D:href></C:calendar-home-set>'
                f'<D:current-user-principal><D:href>{principal}</D:href></D:current-user-principal>'
                '<D:resourcetype><D:principal/></D:resourcetype>'
            )
            return self._multi(request, _multi(_response(path, prop)))
        if path == HOME:
            home = _response(
                path,
                '<D:resourcetype><D:collection/></D:resourcetype><D:displayname>anna</D:displayname>',
            )
            return self._multi(request, _multi(home, *[self._listed(c) for c in self.calendars]))
        for calendar in self.calendars:
            if path == calendar.path:
                return self._multi(request, _multi(self._listed(calendar)))
        return self._answer(request, 404, '', {})

    def _listed(self, calendar: DavCalendar) -> str:
        components = ''.join(f'<C:comp name="{c}"/>' for c in calendar.components)
        return _response(
            calendar.path,
            '<D:resourcetype><D:collection/><C:calendar/></D:resourcetype>'
            f'<D:displayname>{calendar.name}</D:displayname>'
            f'<C:supported-calendar-component-set>{components}</C:supported-calendar-component-set>',
        )

    def _report(
        self, request: requests.PreparedRequest, path: str, call: Call
    ) -> requests.Response:
        found = [c for c in self.calendars if c.path == path]
        if not found:
            return self._answer(request, 404, '', {})
        calendar = found[0]
        if 'sync-collection' in call.body:
            return self._sync_collection(request, calendar, call.body)
        rows = [
            _response(
                f'{calendar.path}{name}',
                f'<D:getetag>"{hash(text) & 0xFFFF}"</D:getetag><C:calendar-data>'
                f'{_escape(text)}</C:calendar-data>',
            )
            for name, text in calendar.objects.items()
        ]
        return self._multi(request, _multi(*rows))

    def _sync_collection(
        self, request: requests.PreparedRequest, calendar: DavCalendar, body: str
    ) -> requests.Response:
        if not self.sync_collection:
            return self._answer(request, 501, '', {})
        token = _between(body, '<D:sync-token>', '</D:sync-token>') or ''
        since = 0
        if token:
            if not token.startswith(f'tok:{calendar.path}:'):
                return self._answer(
                    request,
                    403,
                    f'<D:error {_NS}><D:valid-sync-token/></D:error>',
                    {},
                )
            since = int(token.rsplit(':', 1)[1])
        rows: list[str] = []
        if since == 0:
            rows = [
                _response(f'{calendar.path}{n}', f'<D:getetag>"{hash(t) & 0xFFFF}"</D:getetag>')
                for n, t in calendar.objects.items()
            ]
        else:
            for version, name, deleted in calendar.log:
                if version <= since:
                    continue
                href = f'{calendar.path}{name}'
                if deleted:
                    rows.append(_response(href, '', 'HTTP/1.1 404 Not Found'))
                else:
                    text = calendar.objects[name]
                    rows.append(_response(href, f'<D:getetag>"{hash(text) & 0xFFFF}"</D:getetag>'))
        new = f'tok:{calendar.path}:{calendar.version}'
        return self._multi(request, _multi(*rows, trailer=f'<D:sync-token>{new}</D:sync-token>'))


def _between(text: str, start: str, end: str) -> str | None:
    if start not in text:
        return None
    return text.split(start, 1)[1].split(end, 1)[0]


def _escape(text: str) -> str:
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
