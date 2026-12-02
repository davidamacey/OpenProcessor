"""Curation router sub-module: the phone app's server side (the change feed, devices, backup checks and
the phone's media).

- ``PUT    {L}/phone/devices/{device_id}``   a phone registers or reports (only its own key)
- ``GET    {L}/phone/devices``               the Phones list, most recently seen first
- ``DELETE {L}/phone/devices/{device_id}``   forget a phone: its key is ended, its rows deleted

Chapter 16's other lanes append their routes here, each a thin adapter over one service function. The wire
models are in ``src/schemas/curation/phone.py``. ``{L}`` is ``/library`` under the bound project.

Assumed until chapter 13 joins this line (its ``Principal``, ``request_context`` and key service are not on
it yet): :func:`device_caller` and :class:`AccountsCredentials` are the only two places that name them.
At the join ``device_caller`` becomes ``PrincipalDep`` and the lazy imports become module imports.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated, Any

from fastapi import Depends, Query, Request

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.domain import phone_words as words
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.schemas.curation.phone import DeviceId, DeviceReport, PhoneDevice, PhoneDevices
from src.services.curation.list_cursor import CursorError
from src.services.library.scope import require_library
from src.services.phone import devices


TAG = 'Phone'
_LIBRARY = [Depends(require_library)]
MAX_PAGE = 100
DEFAULT_PAGE = 50


def device_caller(request: Request) -> devices.DeviceCaller:
    """Who asks, from what the chapter 13 ``authenticate`` dependency put on the request."""
    principal: Any = getattr(request.state, 'principal', None)
    if principal is None or principal.user_key is None:
        raise api_error(401, 'credential_refused', words.REFUSAL_WORDS['credential_refused'])
    return devices.DeviceCaller(user_key=principal.user_key, api_key_id=principal.api_key_id)


CallerDep = Annotated[devices.DeviceCaller, Depends(device_caller)]


class AccountsCredentials:
    """:class:`~src.services.phone.devices.CredentialPort` over chapter 13's key service and audit."""

    def __init__(self, request: Request) -> None:
        self._request = request

    async def revoke(self, caller: devices.DeviceCaller, credential: uuid.UUID) -> None:
        from src.core.auth import request_context
        from src.services.accounts import api_keys

        try:
            await api_keys.revoke_key(caller.user_key, credential, request_context(self._request))
        except api_keys.KeyRequestError as exc:
            if (
                exc.code != 'key_not_found'
            ):  # ended already: the retry of a forget that stopped half way
                raise

    async def audit_forgotten(
        self, caller: devices.DeviceCaller, project: uuid.UUID, device_id: uuid.UUID
    ) -> None:
        from src.core.auth import request_context
        from src.services.accounts import audit

        await audit.record(
            'device_forgotten',
            'ok',
            request_context(self._request),
            subject_user_key=caller.user_key,
            project_id=project,
            detail={'device_id': str(device_id)},
        )


def credential_port(request: Request) -> devices.CredentialPort:
    return AccountsCredentials(request)


PortDep = Annotated[devices.CredentialPort, Depends(credential_port)]


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


@router.put(
    '/library/phone/devices/{device_id}',
    response_model=PhoneDevice,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def put_phone_device(
    device_id: DeviceId, body: DeviceReport, caller: CallerDep, session: DbSessionDep
) -> PhoneDevice:
    """A phone registers itself or reports after a run: its counts, switches and last error. Only the
    key the phone connected with may write its row (404 `device_not_found` for any other)."""
    return await devices.report_device(
        session, current_project_id(), device_id, caller, body, now=_now()
    )


@router.get(
    '/library/phone/devices', response_model=PhoneDevices, dependencies=_LIBRARY, tags=[TAG]
)
async def get_phone_devices(
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> PhoneDevices:
    """The phones of the library, most recently seen first, each with served words for its state, and
    a served sentence while the feed is held back by a transaction left open on the server."""
    try:
        return await devices.list_devices(
            session, current_project_id(), cursor=cursor, limit=limit, now=_now()
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.delete(
    '/library/phone/devices/{device_id}',
    response_model=PhoneDevice,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def delete_phone_device(
    device_id: DeviceId, caller: CallerDep, port: PortDep, session: DbSessionDep
) -> PhoneDevice:
    """Forget a phone: its key is ended (its next request is a 401), its row and checkpoints are deleted
    and the act is audited. The photos it backed up stay. Answers the device that was forgotten."""
    return await devices.forget_device(
        session, current_project_id(), device_id, caller, port, now=_now()
    )


__all__ = ['TAG', 'router']
