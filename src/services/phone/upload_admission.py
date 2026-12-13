"""The checks an upload passes before and after its bytes arrive (chapter 16, lane L-UP).

Both ``pre-create`` and ``pre-finish`` run :func:`admit`: the credential is live, the library is one the
person owns, and the device was connected with this very key. Each read opens its own short database
transaction and closes it before returning. ``pre-create`` also refuses a member whose original the server neither
holds nor has accepted (:func:`member_admission`) and an upload for a library that holds as many accepted uploads as
it may (:func:`refuse_while_backlogged`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import phone_uploads as uploads
from src.db.repos.phone_devices import device_by_id
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_uuid
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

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


async def member_original(session: AsyncSession, project: uuid.UUID, of: str) -> int | None:
    """Where the original a member names stands, read under a share lock on the original's accepted row.

    The photo key when the library holds the photo (the member is recorded on it at once), ``None`` when the original
    is accepted and not stored yet (the member waits). The lock comes before the photo is read: the close of that
    original takes the row for update, so it either waits for this transaction and then releases the member, or has
    committed and the photo is read as stored.

    Raises:
        UploadRefusedError: ``upload_original_unknown`` (neither a photo nor an accepted original) or
            ``upload_original_not_stored`` (the original was accepted and the server could not store it).
    """
    row = await uploads.lock_original(session, project, to_uuid(of))
    found = await photo_keys_by_image_id(session, project, [of])
    if of in found:
        return found[of]
    if row is None:
        raise UploadRefusedError('upload_original_unknown')
    if row.state == uploads.FAILED:
        raise UploadRefusedError('upload_original_not_stored')
    return None


async def member_admission(admitted: Admitted, of: str) -> None:
    """Refuse a member whose original (``of``, a wire id) the server neither holds nor has accepted: a short
    transaction of its own."""
    async with (
        async_session_factory()() as session,
        project_tx(session, admitted.project_id),
    ):
        await member_original(session, admitted.project_id, of)


async def refuse_while_backlogged(admitted: Admitted, limit: int) -> None:
    """Refuse an upload while the library holds ``limit`` accepted uploads the server has not finished (503
    ``processing_backlog``, RFC 9110 section 15.6.4): checked at creation, before a byte is sent."""
    async with (
        async_session_factory()() as session,
        project_tx(session, admitted.project_id),
    ):
        live = await uploads.live_count(session, admitted.project_id, limit)
    if live >= limit:
        raise UploadRefusedError('processing_backlog')
