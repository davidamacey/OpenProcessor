"""Curation router sub-module: the library's calendar connection (``{L}`` is ``/library`` of a project).

``GET {L}/calendar/accounts`` lists the connected calendars and says whether the owner has set up the
Google client. ``POST {L}/calendar/accounts/google/start`` begins a Google sign-in (with ``account_id``
set it reconnects that account: there is no other reconnect route) and answers the consent address;
``POST {L}/calendar/accounts/google/complete`` finishes it from the address Google sent the person back
to. ``DELETE {L}/calendar/accounts/{account_id}`` disconnects (`purge`, and `dry_run` to count first). Every route needs a library project (``409 project_not_library``).

``complete`` carries the one-time ``code`` in its body: a request it cannot parse is answered 422
without echoing that body (:class:`_NoEchoRoute`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.config.project_context import current_project, current_project_id
from src.core.db_session import DbSessionDep
from src.core.wire_json import WireRoute
from src.routers.curation._common import router
from src.schemas.curation.library_create import (
    CalendarAccount,
    CalendarAccounts,
    CalendarDisconnect,
    CalendarDisconnectQuery,
    GoogleCompleteRequest,
    GoogleStartRequest,
    OAuthStart,
)
from src.services.library.calendar import accounts
from src.services.library.scope import require_library


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from typing import Any

    from fastapi import Request, Response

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
    when the person cancelled."""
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
