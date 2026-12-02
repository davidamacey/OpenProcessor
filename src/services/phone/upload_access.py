"""Who may upload, and how much: the seam to chapter 13 (accounts), in one place.

The hook route is class ``internal`` (nothing in front of it authenticates it), so the service decides
for itself, from the ``Authorization`` header tusd forwards (``-hooks-http-forward-headers``), whether
the key is live and whose it is. Chapter 13's ``authenticate`` and ``bytes_left`` are not on this
line yet; this module names what the service needs of them (interface facts A1, A4 and A7 of
``chapters/16_lanes/INTERFACE.md``) and nothing else, and :class:`ClosedUploadAccess` refuses
everything until the join writes the adapter that implements :class:`UploadAccess` over them. The
adapter is the only file the join adds; no check of the service moves.

``UploadPrincipal.credential_id`` is the key's ``api_keys.id``, the value ``phone_devices.credential_ref``
holds, so a device is known to belong to the person whose key is presented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    import uuid


@dataclass(frozen=True)
class UploadPrincipal:
    """Who a live ``Authorization`` header names."""

    credential_id: uuid.UUID
    person_key: int


class UploadAccess(Protocol):
    """What the upload hooks ask of the accounts."""

    async def principal_of(self, authorization: str | None, /) -> UploadPrincipal | None:
        """The principal of a bearer key that exists, is unexpired and unrevoked and whose person is
        active, else ``None`` (never an exception: a bad key is a refusal)."""
        ...

    async def owns_library(self, principal: UploadPrincipal, project_id: uuid.UUID, /) -> bool:
        """Whether the person owns the library (fact A4: a phone backs up only into its owner's)."""
        ...

    async def bytes_left(self, principal: UploadPrincipal, project_id: uuid.UUID, /) -> int | None:
        """The bytes the library's owner may still store (chapter 13's ``bytes_left``); ``None`` when
        there is no quota."""
        ...


class ClosedUploadAccess:
    """The access of a tree without chapter 13: nobody is let in."""

    async def principal_of(self, _authorization: str | None, /) -> UploadPrincipal | None:
        return None

    async def owns_library(self, _principal: UploadPrincipal, _project_id: uuid.UUID, /) -> bool:
        return False

    async def bytes_left(
        self, _principal: UploadPrincipal, _project_id: uuid.UUID, /
    ) -> int | None:
        return 0


def get_upload_access() -> UploadAccess:
    """The route's dependency: the join replaces the body with chapter 13's adapter."""
    return ClosedUploadAccess()
