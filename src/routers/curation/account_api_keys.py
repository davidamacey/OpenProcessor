"""``/curation/account/api_keys``: a person makes, lists and revokes their own API keys (chapter 13,
INTERFACE section 8, lane L-KEY).

Session routes: a key can manage no key, and ``authenticate`` refuses one under ``/curation/account/``
before a handler runs. Making a key needs a fresh step-up and, beyond this host, HTTPS (the answer holds a
secret). The secret is in ``ApiKeyCreated`` once and nowhere else. Thin adapters over
``src.services.accounts.api_keys``; the sentences of a refusal are ``account_words.KEY_REQUEST_WORDS``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import Depends, Query, Request, Response

from src.core.auth import Principal, person_scopes, request_context, require_reauth, require_session
from src.domain.access import SCOPES
from src.domain.account_words import KEY_REQUEST_WORDS, KEY_STATE_LABELS, SCOPE_LABELS
from src.routers.curation._api_error import api_error
from src.routers.curation.auth import iso, require_secure_transport
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import (
    AccountPageQuery,
    ApiKeyCreate,
    ApiKeyCreated,
    ApiKeyPage,
    ApiKeyView,
    LabelledChoice,
    ScopeOption,
)
from src.services.accounts import api_keys
from src.services.accounts.sessions import utc_now


if TYPE_CHECKING:
    import datetime as dt

    from fastapi import HTTPException

    from src.domain.api_key_records import KeyRow
    from src.schemas.curation.config_common import ErrorCode

SessionPrincipal = Annotated[Principal, Depends(require_session)]
FreshPrincipal = Annotated[Principal, Depends(require_reauth)]
SecureTransport = Annotated[None, Depends(require_secure_transport)]

_REFUSALS: Final[dict[str, tuple[int, ErrorCode]]] = {
    'scope_not_allowed': (422, 'validation_failed'),
    'expiry_invalid': (422, 'validation_failed'),
    'expiry_past': (422, 'validation_failed'),
    'too_many_keys': (409, 'validation_failed'),
    'library_not_found': (404, 'project_not_found'),
    'key_not_found': (404, 'not_found'),
    'cursor_invalid': (400, 'cursor_invalid'),
}


def _refused(exc: api_keys.KeyRequestError) -> HTTPException:
    status, code = _REFUSALS[exc.code]
    return api_error(status, code, KEY_REQUEST_WORDS[exc.code])


def _state(row: KeyRow, now: dt.datetime) -> str:
    if row.revoked_at is not None:
        return 'revoked'
    if row.expires_at is not None and row.expires_at <= now:
        return 'expired'
    return 'active'


def key_view(row: KeyRow) -> ApiKeyView:
    state = _state(row, utc_now())
    return ApiKeyView(
        key_id=str(row.id),
        name=row.name,
        prefix=row.prefix,
        scopes=row.scopes,
        project_id=None if row.project_id is None else str(row.project_id),
        project_name=row.project_name,
        state=state,
        state_label=KEY_STATE_LABELS[state],
        created_at=iso(row.created_at) or '',
        last_used_at=iso(row.last_used_at),
        expires_at=iso(row.expires_at),
        revoked_at=iso(row.revoked_at),
    )


def _scope_options(principal: Principal) -> list[ScopeOption]:
    allowed = person_scopes(principal.role or 'user')
    return [
        ScopeOption(scope=scope, label=SCOPE_LABELS[scope][0], help=SCOPE_LABELS[scope][1])
        for scope in SCOPES
        if scope in allowed
    ]


@global_router.get('/account/api_keys', response_model=ApiKeyPage, tags=['account'])
async def list_api_keys(
    principal: SessionPrincipal, page: Annotated[AccountPageQuery, Query()]
) -> ApiKeyPage:
    """The caller's live keys, newest first, with the scopes and libraries a new key may use."""
    assert principal.user_key is not None  # a session always has a person
    try:
        found = await api_keys.list_keys(principal.user_key, cursor=page.cursor, limit=page.limit)
    except api_keys.KeyRequestError as exc:
        raise _refused(exc) from exc
    return ApiKeyPage(
        keys=[key_view(row) for row in found.keys],
        scope_options=_scope_options(principal),
        library_options=[
            LabelledChoice(value=str(lib.id), label=lib.display_name) for lib in found.libraries
        ],
        next_cursor=found.next_cursor,
    )


@global_router.post(
    '/account/api_keys', response_model=ApiKeyCreated, status_code=201, tags=['account']
)
async def create_api_key(
    body: ApiKeyCreate, request: Request, principal: FreshPrincipal, _secure: SecureTransport
) -> ApiKeyCreated:
    """Make a key. Its secret is in this answer and is never shown again."""
    assert principal.user_key is not None  # a session always has a person
    try:
        made = await api_keys.create_key(
            principal.user_key,
            allowed_scopes=person_scopes(principal.role or 'user'),
            name=body.name,
            scopes=list(body.scopes),
            project_id=body.project_id,
            expires_at=body.expires_at,
            context=request_context(request),
        )
    except api_keys.KeyRequestError as exc:
        raise _refused(exc) from exc
    return ApiKeyCreated(key=key_view(made.key), secret=made.secret)


@global_router.delete('/account/api_keys/{key_id}', status_code=204, tags=['account'])
async def revoke_api_key(
    key_id: uuid.UUID, request: Request, principal: SessionPrincipal
) -> Response:
    """Revoke one of the caller's keys: it stops working at once."""
    assert principal.user_key is not None  # a session always has a person
    try:
        await api_keys.revoke_key(principal.user_key, key_id, request_context(request))
    except api_keys.KeyRequestError as exc:
        raise _refused(exc) from exc
    return Response(status_code=204)
