"""Who may upload, and how much: the upload hooks' one door to the accounts (chapter 13).

The hook route is class ``internal``; the service decides for itself, from the ``Authorization`` header tusd
forwards (``-hooks-http-forward-headers``), whether the key is live and whose it is.
:class:`AccountUploadAccess` answers over chapter 13 (interface facts A1, A4 and A7 of
``chapters/16_lanes/INTERFACE.md``):

* the principal is a **device key**: a ``person`` key (statement A2 through ``credentials.lookup_key``) that is
  unrevoked and unexpired, whose person is ``active``, that holds the ``upload`` scope and that is not limited
  to one library (fact A1: the device connect makes exactly such a key, ``device_connect.DEVICE_KEY_SCOPES``);
  anything else, a malformed header included, is ``None``;
* a phone backs up only into a library its person **owns** (fact A4: a share grant is not a membership), read
  as that person (statement A3);
* the bytes left are the person's (``quota.usage``, statement A16); as the owner of the library they are the
  library's. A person whose quota cannot be read may store nothing.

A database that cannot be reached is not a refusal: the error reaches tusd as a failed hook, which the phone
retries, never as a dead credential. There is no switch that closes uploads: the ``phone-upload`` service is
what a deployment runs or not.

``UploadPrincipal.credential_id`` is the key's ``api_keys.id``, the value ``phone_devices.credential_ref``
holds, so a device is known to belong to the person whose key is presented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from src.db.repos import project_members
from src.services.accounts import AccountRefusalError, credentials, quota, sessions


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from src.domain.account_records import KeyRecord

UPLOAD_SCOPE: Final = 'upload'
"""The scope ``required_scope`` asks of an ``internal`` route, and one of the device key's four."""


@dataclass(frozen=True)
class UploadPrincipal:
    """Who a live ``Authorization`` header names."""

    credential_id: uuid.UUID
    person_key: int


class UploadAccess(Protocol):
    """What the upload hooks ask of the accounts."""

    async def principal_of(self, authorization: str | None, /) -> UploadPrincipal | None:
        """The principal of a live device key, else ``None`` (a bad key is a refusal, never an exception;
        an unreachable database still raises)."""
        ...

    async def owns_library(self, principal: UploadPrincipal, project_id: uuid.UUID, /) -> bool:
        """Whether the person owns the library (fact A4: a phone backs up only into its owner's)."""
        ...

    async def bytes_left(self, principal: UploadPrincipal, project_id: uuid.UUID, /) -> int | None:
        """The bytes the library's owner may still store (chapter 13's ``bytes_left``); ``None`` when
        there is no quota."""
        ...


def _device_principal(record: KeyRecord | None, now: dt.datetime) -> UploadPrincipal | None:
    if (
        record is None
        or record.kind != 'person'
        or record.user_key is None
        or record.state != 'active'
        or record.project_id is not None
        or UPLOAD_SCOPE not in record.scopes
        or not credentials.key_is_live(record, now)
    ):
        return None
    return UploadPrincipal(credential_id=record.id, person_key=record.user_key)


class AccountUploadAccess:
    """The upload hooks' access over chapter 13's keys, owners and quotas."""

    async def principal_of(self, authorization: str | None, /) -> UploadPrincipal | None:
        secret = None if authorization is None else credentials.bearer_secret(authorization)
        if secret is None:
            return None
        return _device_principal(await credentials.lookup_key(secret), sessions.utc_now())

    async def owns_library(self, principal: UploadPrincipal, project_id: uuid.UUID, /) -> bool:
        person = principal.person_key
        async with credentials.person_tx(person, 'phone upload: library owner') as session:
            return await project_members.member_role(session, project_id, person) == 'owner'

    async def bytes_left(self, principal: UploadPrincipal, _project_id: uuid.UUID, /) -> int | None:
        try:
            usage = await quota.usage(principal.person_key)
        except AccountRefusalError:
            return 0
        return usage.bytes_left


def get_upload_access() -> UploadAccess:
    """The route's dependency."""
    return AccountUploadAccess()
