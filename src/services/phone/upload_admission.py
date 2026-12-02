"""The checks an upload passes before and after its bytes arrive (chapter 16, lane L-UP).

Both ``pre-create`` and ``pre-finish`` run :func:`admit`: the credential is live, the library is one the
person owns, and the device was connected with this very key. Each read opens its own short database
transaction and closes it before returning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos.phone_devices import device_by_id
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

    from src.config.projects import ProjectRecord
    from src.services.phone.upload_access import UploadAccess, UploadPrincipal
    from src.services.phone.upload_facts import UploadFacts

type Binder = Callable[[str], Awaitable[ProjectRecord]]
"""Binds the library named by its slug for the rest of the request (a route's binding of a project);
any failure to bind is a refusal, so a caller learns nothing of which slugs exist."""


@dataclass(frozen=True)
class Admitted:
    """An upload whose credential, library and device have been checked."""

    facts: UploadFacts
    principal: UploadPrincipal
    project_id: uuid.UUID
    project_key: int
    device_key: int


async def _library(bind: Binder, slug: str) -> tuple[uuid.UUID, int]:
    """The id and lock key of the library the slug names; a project that is not a library is refused
    the way an unknown one is."""
    record = await bind(slug)
    if record.kind != 'library' or record.id is None or record.lock_key is None:
        raise UploadRefusedError('library_not_writable')
    return record.id, record.lock_key


async def admit(
    authorization: str | None,
    facts: UploadFacts,
    *,
    access: UploadAccess,
    bind: Binder,
) -> Admitted:
    """The checks both ``pre-create`` and ``pre-finish`` make: the credential is live, the library is
    one the person owns, and the device is theirs (it was connected with this very key)."""
    principal = await access.principal_of(authorization)
    if principal is None:
        raise UploadRefusedError('credential_refused')
    project_id, project_key = await _library(bind, facts.library)
    if not await access.owns_library(principal, project_id):
        raise UploadRefusedError('library_not_writable')
    async with async_session_factory()() as session, project_tx(session, project_id):
        device = await device_by_id(session, project_id, facts.device_id)
    if device is None or device.credential_ref != principal.credential_id:
        raise UploadRefusedError('device_not_found')
    return Admitted(facts, principal, project_id, project_key, device.device_key)


async def original_key(admitted: Admitted) -> int | None:
    """The photo key of the original a member names, ``None`` when the library has no such photo (a
    member of nothing is refused, see ``UploadRefusedError('upload_original_unknown')``)."""
    if admitted.facts.of is None:
        return None
    async with async_session_factory()() as session, project_tx(session, admitted.project_id):
        found = await photo_keys_by_image_id(session, admitted.project_id, [admitted.facts.of])
    return found.get(admitted.facts.of)
