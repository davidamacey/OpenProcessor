"""Curation router sub-module: the library's calendar connection (``{L}`` is ``/library`` of a project).

``GET {L}/calendar/accounts`` lists the connected calendars and says whether the owner has set up the
Google client. ``POST {L}/calendar/accounts/google/start`` begins a Google sign-in (with ``account_id``
set it reconnects that account: there is no other reconnect route) and answers the consent address;
``POST {L}/calendar/accounts/google/complete`` finishes it from the address Google sent the person back
to. ``POST {L}/calendar/accounts/caldav`` connects a CalDAV server by address, user name and password (the
password is written once and never served);
``GET {L}/calendar/accounts/{account_id}/caldav`` reads back the address and user name to reconnect with. ``GET {L}/holidays`` lists the holidays of a year for the library's country; ``GET {L}/holiday-countries`` and ``GET {L}/holiday-countries/{country}/regions`` list the countries and regions the holiday setting can name. ``DELETE {L}/calendar/accounts/{account_id}`` disconnects (`purge`, and `dry_run` to count first). Every route needs a library project (``409 project_not_library``).

``complete`` carries the one-time ``code`` in its body: a request it cannot parse is answered 422
without echoing that body (:class:`_NoEchoRoute`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from src.config.project_context import current_project, current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.core.wire_json import WireRoute
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_calendar import (
    BirthdayLink,
    BirthdayLinkRequest,
    CaldavConnection,
    CaldavRequest,
    CalendarAccount,
    CalendarAccounts,
    CalendarDisconnect,
    CalendarDisconnectQuery,
    CalendarEvents,
    CalendarEventsQuery,
    CalendarMatches,
    CalendarMatchesQuery,
    CalendarMatchResult,
    CalendarSources,
    CalendarSourcesPatch,
    GoogleCompleteRequest,
    GoogleStartRequest,
    HolidayCountries,
    HolidayRegions,
    Holidays,
    HolidaysQuery,
    IcsUrlRequest,
    OAuthStart,
)
from src.services.curation.list_cursor import CursorError
from src.services.library.calendar import (
    accounts,
    birthdays,
    caldav_accounts,
    events,
    holiday_list,
    ics_accounts,
    ics_fetch,
    matching,
    sources,
)
from src.services.library.scope import require_library


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from typing import Any

    from fastapi import Response

TAG = 'Library calendar'
LIBRARY = [Depends(require_library)]


class _NoEchoRoute(WireRoute):
    """A route whose 422 names the failing fields and says why, but never echoes the input: FastAPI's
    default 422 repeats the offending value, and here that value is an address holding a sign-in code
    (https://fastapi.tiangolo.com/how-to/custom-request-and-route/)."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                shown = [
                    {'type': e['type'], 'loc': e['loc'], 'msg': e['msg']} for e in exc.errors()
                ]
                return JSONResponse(status_code=422, content={'detail': shown})

        return guarded


@router.get(
    '/library/calendar/accounts',
    response_model=CalendarAccounts,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_calendar_accounts(session: DbSessionDep) -> CalendarAccounts:
    """The connected calendars with their state, and `google_client_configured`: false until the owner
    has placed the Google client file, so the screen can say what is missing."""
    return await accounts.list_accounts(session, current_project_id())


@router.post(
    '/library/calendar/accounts/google/start',
    response_model=OAuthStart,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def start_google_sign_in(body: GoogleStartRequest, session: DbSessionDep) -> OAuthStart:
    """Begin a Google sign-in and answer the consent address; `account_id` reconnects that account.
    `409 google_client_missing` until the owner has set up the client; the state lives ten minutes."""
    return await accounts.start_google(
        session, current_project_id(), current_project().record.slug, body.account_id
    )


async def complete_google_sign_in(
    body: GoogleCompleteRequest, session: DbSessionDep
) -> CalendarAccount:
    """Finish the sign-in from the address Google sent the person back to (the loopback redirect, or
    the address pasted from another browser). `400 oauth_state_invalid` for an unknown, used, expired
    or foreign state, `400 oauth_scope_missing` when a scope was not granted, `400 oauth_cancelled`
    when the person canceled."""
    return await accounts.complete_google(
        session, current_project_id(), current_project().record.slug, body.redirected_url
    )


router.add_api_route(
    '/library/calendar/accounts/google/complete',
    complete_google_sign_in,
    methods=['POST'],
    response_model=CalendarAccount,
    tags=[TAG],
    dependencies=LIBRARY,
    route_class_override=_NoEchoRoute,
)

_ICS_BODY = {
    'requestBody': {
        'required': True,
        'content': {
            'multipart/form-data': {
                'schema': {
                    'type': 'object',
                    'required': ['file'],
                    'properties': {'file': {'type': 'string', 'format': 'binary'}},
                }
            },
            'application/json': {
                'schema': {
                    'type': 'object',
                    'required': ['url'],
                    'properties': {'url': {'type': 'string', 'minLength': 1, 'maxLength': 2000}},
                }
            },
        },
    }
}


async def add_ics_account(request: Request, session: DbSessionDep) -> CalendarAccount:
    """Add a calendar from an ICS file (multipart field `file`: a snapshot of its entries) or from a
    secret link (JSON `{url}`: https only, kept sealed like a token and polled every 15 minutes). A link
    that is not https or points inside this deployment answers `422 calendar_url_denied`; a file or link
    that is not a calendar `422 ics_invalid`; too large `413 ics_too_large`."""
    project = current_project_id()
    if request.headers.get('content-type', '').startswith('application/json'):
        try:
            link = IcsUrlRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc
        return await ics_accounts.add_link(session, project, link.url)
    sent = (await request.form()).get('file')
    if not isinstance(sent, UploadFile):
        raise api_error(422, 'invalid_request', 'send the calendar as the multipart field `file`')
    return await ics_accounts.add_file(
        session, project, sent.filename, await sent.read(ics_fetch.MAX_BYTES + 1)
    )


router.add_api_route(
    '/library/calendar/accounts/ics',
    add_ics_account,
    methods=['POST'],
    status_code=201,
    response_model=CalendarAccount,
    tags=[TAG],
    dependencies=LIBRARY,
    route_class_override=_NoEchoRoute,
    openapi_extra=_ICS_BODY,
)


async def add_caldav_account(body: CaldavRequest, session: DbSessionDep) -> CalendarAccount:
    """Connect a CalDAV calendar (iCloud with an app-specific password, Nextcloud, Fastmail) by server
    address, user name and password. The password is sealed like a token and never served or logged; the
    same server and user connected again replaces it. The server's calendars are listed switched off, as
    Google's are. `422 calendar_url_denied` for an address that is not https or points inside this
    deployment, `422 caldav_auth_failed` for a refused password, `502 caldav_unreachable` or
    `502 caldav_refused` for a server that does not answer or does not speak CalDAV,
    `409 calendar_account_limit`."""
    return await caldav_accounts.connect(session, current_project_id(), body)


router.add_api_route(
    '/library/calendar/accounts/caldav',
    add_caldav_account,
    methods=['POST'],
    status_code=201,
    response_model=CalendarAccount,
    tags=[TAG],
    dependencies=LIBRARY,
    route_class_override=_NoEchoRoute,
)


@router.get(
    '/library/calendar/accounts/{account_id}/caldav',
    response_model=CaldavConnection,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_caldav_connection(account_id: str, session: DbSessionDep) -> CaldavConnection:
    """The server address and user name a CalDAV account was connected with, to prefill its reconnect
    form; never the password. `404 not_found` for no CalDAV account of that id or one with no readable
    stored connection, `503 calendar_secrets_unavailable`."""
    return await caldav_accounts.connection(session, current_project_id(), account_id)


@router.delete(
    '/library/calendar/accounts/{account_id}',
    response_model=CalendarDisconnect,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def disconnect_calendar_account(
    account_id: str, q: Annotated[CalendarDisconnectQuery, Query()], session: DbSessionDep
) -> CalendarDisconnect:
    """Revoke the account's Google grant and delete its secret. `purge=false` keeps the stored entries
    as a frozen snapshot; `purge=true` also deletes the calendars, entries and matches and answers the
    counts. `dry_run=true` deletes nothing and answers the counts a purge would delete, for the
    confirmation dialog. `revoked` is false when Google could not be reached: remove the app in your
    Google account then."""
    return await accounts.disconnect(
        session, current_project_id(), account_id, purge=q.purge, dry_run=q.dry_run
    )


@router.get(
    '/library/calendar/accounts/{account_id}/sources',
    response_model=CalendarSources,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_calendar_sources(account_id: str, session: DbSessionDep) -> CalendarSources:
    """The account's calendars, each switched on or off. A new sign-in lists them all switched off."""
    return await sources.list_sources(session, current_project_id(), account_id)


@router.patch(
    '/library/calendar/accounts/{account_id}/sources',
    response_model=CalendarSources,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def patch_calendar_sources(
    account_id: str, body: CalendarSourcesPatch, session: DbSessionDep
) -> CalendarSources:
    """Switch calendars on or off. The sync reads the calendars that are on; the entries of one that is
    switched off stay stored and are left out of every list. 404 for a calendar the account does not hold."""
    return await sources.patch_sources(session, current_project_id(), account_id, body)


@router.post(
    '/library/calendar/accounts/{account_id}/sync',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def sync_calendar_account(
    account_id: str, session: DbSessionDep, _job_key: JobStartKey = None
) -> JobRefWire:
    """Sync the account's switched-on calendars now (the 15-minute tick starts the same job). 409
    `calendar_needs_reauth` until the person reconnects, 409 `job_busy` while one of its syncs runs."""
    return await sources.start_sync(session, current_project_id(), account_id)


@router.get(
    '/library/calendar/events',
    response_model=CalendarEvents,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_calendar_events(
    q: Annotated[CalendarEventsQuery, Query()], session: DbSessionDep
) -> CalendarEvents:
    """The entries of the switched-on calendars that start between `from` and `to` (ISO dates,
    inclusive, at most 800 days), in start order; a recurring entry is listed by its stored
    occurrences, as Google listed them at the last sync. A timed entry is at its
    own local time, an all-day one a date; a private entry's title is a served word."""
    try:
        return await events.list_events(session, current_project_id(), q)
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.get(
    '/library/calendar/matches',
    response_model=CalendarMatches,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_calendar_matches(
    q: Annotated[CalendarMatchesQuery, Query()], session: DbSessionDep
) -> CalendarMatches:
    """The calendar entries matched to events, newest first, a page at a time: `state=suggested` (the
    default) are the ones to review. An entry is suggested for an event when most of the event's photos
    were taken inside it; the reasons say why. Nothing is applied until a person accepts it."""
    try:
        return await matching.list_matches(session, current_project_id(), q)
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.post(
    '/library/calendar/matches/{match_id}/accept',
    response_model=CalendarMatchResult,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def accept_calendar_match(match_id: str, session: DbSessionDep) -> CalendarMatchResult:
    """Accept a match: the event takes the entry's title in the lists. 404 for an unknown match."""
    return await matching.decide(session, current_project_id(), match_id, 'accepted')


@router.post(
    '/library/calendar/matches/{match_id}/reject',
    response_model=CalendarMatchResult,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def reject_calendar_match(match_id: str, session: DbSessionDep) -> CalendarMatchResult:
    """Reject a match: it is not suggested again for this pair. 404 for an unknown match."""
    return await matching.decide(session, current_project_id(), match_id, 'rejected')


@router.put(
    '/library/calendar/events/{calendar_event_id}/person',
    response_model=BirthdayLink,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def link_birthday_person(
    calendar_event_id: str, body: BirthdayLinkRequest, session: DbSessionDep
) -> BirthdayLink:
    """Say whose birthday a birthday entry is (every occurrence of its series takes the person), or clear
    the link with a null `person_id`. 404 for an unknown entry; 422 `validation_failed` for an entry that
    is not a birthday or a person the library does not hold."""
    return await birthdays.link_person(session, current_project_id(), calendar_event_id, body)


@router.get('/library/holidays', response_model=Holidays, tags=[TAG], dependencies=LIBRARY)
async def list_holidays(q: Annotated[HolidaysQuery, Query()], session: DbSessionDep) -> Holidays:
    """The holidays of `year` for the holiday country and region of the library settings, in date order;
    an empty list with a null country while none is set, 422 `holiday_place_unsupported` when the set
    country or region is not one the holiday data knows."""
    return await holiday_list.holidays_of_year(session, current_project_id(), q.year)


@router.get(
    '/library/holiday-countries', response_model=HolidayCountries, tags=[TAG], dependencies=LIBRARY
)
async def list_holiday_countries() -> HolidayCountries:
    """The countries the holiday setting can name, with their display names, in name order."""
    return holiday_list.countries()


@router.get(
    '/library/holiday-countries/{country}/regions',
    response_model=HolidayRegions,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_holiday_regions(country: str) -> HolidayRegions:
    """The regions of `country` with holidays of their own, with display names, in name order (an empty
    list for a country without any); 422 `holiday_place_unsupported` for a country the holiday data does
    not know."""
    return await holiday_list.regions_of(country)
