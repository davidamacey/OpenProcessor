"""The blocking calls to Google: the code exchange, the revoke and the Calendar API reads.

``google-auth-oauthlib`` and ``google-auth`` are built on ``requests`` and block, so every function here
runs in a thread (``asyncio.to_thread``) of its async caller and carries an explicit timeout
(connect and read, and a total bound for a refresh plus the call).

* Sign-in: ``Flow`` with PKCE, the loopback redirect (Google, "OAuth 2.0 for iOS and desktop apps";
  google-auth-oauthlib ``flow`` module). The code is exchanged by ``fetch_token(code=...)``, not with the
  whole redirected address: oauthlib refuses an ``http`` address there, and the loopback redirect is one.
* Calls: ``AuthorizedSession`` refreshes the access token itself from the refresh token; the access token
  lives in that object and is never stored.
* Revoke: ``POST https://oauth2.googleapis.com/revoke`` with the token in the form body, so it is in no
  URL and in no access log.

Nothing here logs a token, a code or a response body, and an error carries only a kind.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal
from urllib.parse import quote

import requests
from google.auth.exceptions import GoogleAuthError, RefreshError, TransportError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2 import id_token
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from oauthlib.oauth2.rfc6749.errors import OAuth2Error

from src.domain.calendar_events import FIELDS as EVENT_FIELDS
from src.domain.calendar_remote import RemoteCalendar


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    from google.auth.transport import Response

    from src.services.library.calendar.client_keys import GoogleClient

SCOPE_CALENDAR_LIST: Final = 'https://www.googleapis.com/auth/calendar.calendarlist.readonly'
SCOPE_EVENTS: Final = 'https://www.googleapis.com/auth/calendar.events.readonly'
SCOPE_OPENID: Final = 'openid'
CALENDAR_SCOPES: Final = (SCOPE_CALENDAR_LIST, SCOPE_EVENTS)
SCOPES: Final = (SCOPE_OPENID, *CALENDAR_SCOPES)
"""What sign-in asks for: ``openid`` makes Google send the ``id_token`` whose ``sub`` names the person."""
ID_TOKEN_SKEW_S: Final = 10
CALENDAR_API: Final = 'https://www.googleapis.com/calendar/v3'
REVOKE_URL: Final = 'https://oauth2.googleapis.com/revoke'
TIMEOUT_S: Final = (10.0, 30.0)
"""``(connect, read)`` seconds of every request."""
TOTAL_S: Final = 90.0
"""The most one ``AuthorizedSession`` call may take, a token refresh included."""
CALENDAR_PAGE: Final = 250
EVENT_PAGE: Final = 250
MAX_PAGES: Final = 40

# requests-oauthlib and oauthlib log the token request body (the code, the PKCE verifier, the client
# secret) and the token answer (both tokens) at DEBUG. They are held at WARNING whatever the root level.
for _noisy in ('oauthlib', 'requests_oauthlib'):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

ErrorKind = Literal['revoked', 'rate_limited', 'gone', 'unavailable', 'refused']


class GoogleError(RuntimeError):
    """A call to Google failed. ``kind`` says how; the message never holds a token or a body.

    ``revoked``: the grant is gone (``invalid_grant``: the person revoked access, six idle months, a
    password change). ``rate_limited``: 403 ``usageLimits`` or 429. ``gone``: 410, the sync token
    expired. ``unavailable``: the network or a 5xx. ``refused``: anything else Google answered.
    """

    def __init__(self, kind: ErrorKind) -> None:
        super().__init__(f'Google call failed: {kind}')
        self.kind: ErrorKind = kind


@dataclass(frozen=True)
class TokenGrant:
    """What the code exchange yields: the long-lived secret and the scopes the person granted."""

    refresh_token: str
    scopes: frozenset[str]
    subject: str
    """The OpenID ``sub``: Google's stable id of the person, from a verified ``id_token``."""


def missing_scopes(granted: frozenset[str] | set[str]) -> list[str]:
    """The required scopes the person did not grant."""
    return [s for s in SCOPES if s not in granted]


def _scopes_of(raw: Any) -> frozenset[str]:
    if isinstance(raw, str):
        return frozenset(raw.split())
    return frozenset(raw or ())


def flow_for(client: GoogleClient, redirect_uri: str, code_verifier: str | None) -> Flow:
    """The ``Flow`` of the owner's client: PKCE with ``code_verifier`` when one is given."""
    return Flow.from_client_config(
        client.config,
        scopes=list(SCOPES),
        redirect_uri=redirect_uri,
        code_verifier=code_verifier,
        autogenerate_code_verifier=code_verifier is None,
    )


def authorization_url(client: GoogleClient, redirect_uri: str, state: str) -> tuple[str, str]:
    """``(address, code_verifier)``: the consent address (``access_type=offline``, ``prompt=consent``
    so a refresh token comes every time, ``S256`` challenge) and the verifier to keep for the exchange."""
    flow = flow_for(client, redirect_uri, None)
    address, _ = flow.authorization_url(
        state=state, prompt='consent', include_granted_scopes='false'
    )
    assert flow.code_verifier is not None
    return address, flow.code_verifier


def exchange_code(
    client: GoogleClient, redirect_uri: str, code_verifier: str, code: str
) -> TokenGrant:
    """Trade the one-time ``code`` for the refresh token and the person's verified OpenID ``sub``.

    Raises:
        GoogleError: Google refused the code (``refused``), or did not answer (``unavailable``), or
            sent no refresh token or no verifiable ``id_token`` (``refused``).
    """
    flow = flow_for(client, redirect_uri, code_verifier)
    try:
        token = flow.fetch_token(code=code, timeout=TIMEOUT_S)
        scopes = _scopes_of(token.get('scope'))
    except Warning as changed:
        # oauthlib raises this when the granted scopes differ from the requested ones (``scope_changed`` in
        # ``oauthlib.oauth2.rfc6749.parameters`` sets the token response on the instance as ``token``). The
        # caller refuses a missing scope, and revokes what was issued.
        token = dict(vars(changed)['token'])
        scopes = _scopes_of(token.get('scope'))
    except OAuth2Error:
        raise GoogleError('refused') from None
    except requests.RequestException:
        raise GoogleError('unavailable') from None
    refresh = token.get('refresh_token')
    if not isinstance(refresh, str) or not refresh:
        raise GoogleError('refused')
    return TokenGrant(refresh, scopes, _verified_subject(token.get('id_token'), client))


class _BoundedRequest(Request):
    """``google.auth``'s requests transport with a bounded default timeout (its own default is 120 s):
    ``id_token.verify_oauth2_token`` calls it for Google's certificates without passing one."""

    def __call__(
        self,
        url: str,
        method: str = 'GET',
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = TIMEOUT_S[1],
        **kwargs: Any,
    ) -> Response:
        response: Response = super().__call__(url, method, body, headers, timeout, **kwargs)
        return response


def _verified_subject(id_token_text: Any, client: GoogleClient) -> str:
    """The ``sub`` of the ``id_token``, after google-auth's documented verifier checked the signature
    against Google's published certificates, the audience (this client), the issuer and the expiry
    (https://google-auth.readthedocs.io/en/latest/reference/google.oauth2.id_token.html).

    Raises:
        GoogleError: ``refused`` when there is no token, it is not vouched for, or it has no ``sub``;
            ``unavailable`` when the certificates cannot be fetched.
    """
    if not isinstance(id_token_text, str) or not id_token_text:
        raise GoogleError('refused')
    session = requests.Session()
    try:
        claims = id_token.verify_oauth2_token(
            id_token_text,
            _BoundedRequest(session),
            audience=client.parameters['client_id'],
            clock_skew_in_seconds=ID_TOKEN_SKEW_S,
        )
    except TransportError:
        raise GoogleError('unavailable') from None
    except (ValueError, GoogleAuthError):
        raise GoogleError('refused') from None
    finally:
        session.close()
    subject = claims.get('sub')
    if not isinstance(subject, str) or not subject:
        raise GoogleError('refused')
    return subject


def revoke(token: str) -> bool:
    """Revoke the grant (every scope Google issued to the project for the person). ``True`` when Google
    confirms, or says the token is already invalid; ``False`` when it could not be reached or refused."""
    try:
        answer = requests.post(
            REVOKE_URL,
            data={'token': token},
            headers={'Content-Type': 'application/x-www-form-urlencoded'},
            timeout=TIMEOUT_S,
        )
    except requests.RequestException:
        return False
    return answer.status_code == 200 or _says_invalid_token(answer)


def _says_invalid_token(answer: requests.Response) -> bool:
    if answer.status_code != 400:
        return False
    try:
        return bool(answer.json().get('error') == 'invalid_token')
    except ValueError:
        return False


class GoogleApi:
    """The Calendar API through one ``AuthorizedSession``; close it when done."""

    def __init__(self, client: GoogleClient, refresh_token: str) -> None:
        parameters = client.parameters
        credentials = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri=parameters['token_uri'],
            client_id=parameters['client_id'],
            client_secret=parameters['client_secret'],
            scopes=list(CALENDAR_SCOPES),
        )
        self._session = AuthorizedSession(credentials, refresh_timeout=TIMEOUT_S[1])

    def close(self) -> None:
        self._session.close()

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """One GET of the Calendar API as JSON.

        Raises:
            GoogleError: with the kind of :class:`GoogleError`.
        """
        try:
            answer = self._session.request(
                'GET',
                f'{CALENDAR_API}{path}',
                params=params,
                timeout=TIMEOUT_S,
                max_allowed_time=TOTAL_S,
            )
        except RefreshError as exc:
            raise GoogleError(
                'revoked' if 'invalid_grant' in str(exc.args) else 'refused'
            ) from None
        except (GoogleAuthError, requests.RequestException):
            raise GoogleError('unavailable') from None
        return _json_or_error(answer)

    def list_calendars(self) -> list[RemoteCalendar]:
        """Every calendar of the person (``calendarList.list``, paged)."""
        found: list[RemoteCalendar] = []
        token: str | None = None
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {
                'maxResults': CALENDAR_PAGE,
                'fields': 'nextPageToken,items(id,summary,summaryOverride,timeZone,primary)',
            }
            if token:
                params['pageToken'] = token
            page = self.get('/users/me/calendarList', params)
            found.extend(
                RemoteCalendar(
                    external_id=str(item['id']),
                    title=str(item.get('summaryOverride') or item.get('summary') or item['id']),
                    time_zone=str(item.get('timeZone') or 'UTC'),
                    primary=bool(item.get('primary')),
                )
                for item in page.get('items', ())
            )
            token = page.get('nextPageToken')
            if not token:
                break
        return found

    def list_events(
        self,
        calendar_id: str,
        *,
        sync_token: str | None,
        page_token: str | None,
        with_description: bool,
    ) -> dict[str, Any]:
        """One page of ``events.list`` of a calendar. With a ``sync_token`` the call sends the same
        parameters as the full pass (Google refuses a token with a time window or a filter) and answers
        what changed since, deleted entries included; ``nextSyncToken`` is on the last page only.

        Raises:
            GoogleError: ``gone`` when the sync token was dropped (410), else as :meth:`get`.
        """
        item = f'{EVENT_FIELDS},description' if with_description else EVENT_FIELDS
        params: dict[str, Any] = {
            'maxResults': EVENT_PAGE,
            'singleEvents': 'false',
            'showDeleted': 'true',
            'fields': f'nextPageToken,nextSyncToken,items({item})',
        }
        if sync_token:
            params['syncToken'] = sync_token
        if page_token:
            params['pageToken'] = page_token
        return self.get(f'/calendars/{quote(calendar_id, safe="")}/events', params)

    def list_instances(
        self,
        calendar_id: str,
        event_id: str,
        *,
        time_min: dt.datetime,
        time_max: dt.datetime,
        page_size: int,
        page_token: str | None,
        with_description: bool,
    ) -> dict[str, Any]:
        """One page of ``events.instances``: the occurrences of one recurring entry that end after
        ``time_min`` and start before ``time_max`` (aware instants, sent as RFC 3339), in start order.
        Google applies the rule, its exceptions and cancellations; a cancelled occurrence is not listed
        (``showDeleted`` is off).

        Raises:
            GoogleError: as :meth:`get`.
        """
        item = f'{EVENT_FIELDS},description' if with_description else EVENT_FIELDS
        params: dict[str, Any] = {
            'timeMin': time_min.isoformat(),
            'timeMax': time_max.isoformat(),
            'maxResults': page_size,
            'fields': f'nextPageToken,items({item})',
        }
        if page_token:
            params['pageToken'] = page_token
        path = (
            f'/calendars/{quote(calendar_id, safe="")}/events/{quote(event_id, safe="")}/instances'
        )
        return self.get(path, params)


def _json_or_error(answer: requests.Response) -> dict[str, Any]:
    if answer.status_code == 200:
        try:
            body = answer.json()
        except ValueError:
            raise GoogleError('unavailable') from None
        if isinstance(body, dict):
            return body
        raise GoogleError('unavailable')
    raise GoogleError(_kind_of(answer))


def _kind_of(answer: requests.Response) -> ErrorKind:
    status = answer.status_code
    if status == 410:
        return 'gone'
    if status == 429 or (status == 403 and _is_usage_limit(answer)):
        return 'rate_limited'
    if status in (401, 403):
        return 'revoked' if status == 401 else 'refused'
    return 'unavailable' if status >= 500 else 'refused'


def _is_usage_limit(answer: requests.Response) -> bool:
    try:
        errors = answer.json().get('error', {}).get('errors', ())
    except (ValueError, AttributeError):
        return False
    return any(e.get('domain') == 'usageLimits' for e in errors if isinstance(e, dict))
