"""What a phone asks before and after it uploads: which of its files the library holds (the presence check,
planning only) and whether a stored copy is safe (verify, the only answer that lets the phone delete)
(chapter 16 INTERFACE section 8, items 1 and 4).

``check`` reads ``photos`` by the content id the phone derived from a file (S7, one statement for up to
1,000 ids); ``present`` is a plan, never a proof: the content id samples 48 KiB, so two files can share it.
``verify`` is the proof: ``kept`` only when the photo exists, its ``content_sha256`` equals the one the
phone computed over the whole file, and the front finds the kept original in the store (S9, then the
front's ``originals_present``, called with no session open). Every other case is named, so the phone never
deletes on a guess:

- ``missing``: the library holds no photo with that id;
- ``different``: it holds that id with other bytes (the phone uploads the file again, and the server's
  collision rule keeps both);
- ``not_stored``: it holds the photo but not a copy the phone may rely on: the file is gone from the store,
  is read in place from a folder this server does not keep, the photo has no SHA-256 yet, or it is in the
  server's trash (the phone deletes its own copy on ``kept``, and a trash that expires would lose the photo
  everywhere).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Protocol

from src.db.repos import phone_devices as repo
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.phone import (
    BackupCheckAnswer,
    BackupCheckRequest,
    CheckResult,
    VerifyAnswer,
    VerifyOutcome,
    VerifyRequest,
    VerifyResult,
)
from src.services.phone import devices


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path_errors import PhotoPathError


class OriginalsFront(Protocol):
    """The one call of the front's client that verify makes."""

    async def originals_present(
        self, project_key: int, keys: Sequence[str]
    ) -> list[bool | PhotoPathError]: ...


async def _require_device(
    session: AsyncSession, project: uuid.UUID, device_id: str, caller: devices.DeviceCaller
) -> None:
    """The device must be registered with the key that asks: the same rule as the feed's."""
    if caller.api_key_id is None:
        raise devices.refusal(401, 'credential_refused')
    async with project_tx(session, project):
        row = await repo.device_by_id(session, project, uuid.UUID(device_id))
    if row is None or row.credential_ref != caller.api_key_id:
        raise devices.not_found()


def _uuid_of(wire: str) -> uuid.UUID | None:
    try:
        return to_uuid(wire)
    except WireIdError:
        return None


async def check(
    session: AsyncSession,
    project: uuid.UUID,
    caller: devices.DeviceCaller,
    body: BackupCheckRequest,
) -> BackupCheckAnswer:
    """Which of the items the library holds, one answer per item in the order asked (S7)."""
    await _require_device(session, project, body.device_id, caller)
    asked = [_uuid_of(i.image_id) for i in body.items]
    async with project_tx(session, project):
        held = await repo.present_image_ids(session, project, sorted({a for a in asked if a}))
    return BackupCheckAnswer(
        items=[
            CheckResult(ref=i.ref, state='present' if a in held else 'absent')
            for i, a in zip(body.items, asked, strict=True)
        ]
    )


def _file_of(row: repo.VerifyRow, sha: bytes) -> str | None:
    """The key of the file of ``row`` whose bytes are ``sha``: the original, else one of its Live clips (a clip
    is verified under its still's image id, with the clip's own SHA-256); ``None`` when none has those bytes."""
    if row.content_sha256 == sha:
        return row.storage_key
    return next((c.storage_key for c in row.clips if c.content_sha256 == sha), None)


async def verify(
    session: AsyncSession,
    project: uuid.UUID,
    project_key: int,
    caller: devices.DeviceCaller,
    body: VerifyRequest,
    front: OriginalsFront,
) -> VerifyAnswer:
    """Prove the stored copies (S9, then the front's ``originals_present`` outside the session)."""
    await _require_device(session, project, body.device_id, caller)
    asked = [_uuid_of(i.image_id) for i in body.items]
    async with project_tx(session, project):
        held = await repo.verify_rows(session, project, sorted({a for a in asked if a}))
    results: list[VerifyResult] = ['missing'] * len(body.items)
    to_ask: dict[str, list[int]] = {}
    for n, (item, wanted) in enumerate(zip(body.items, asked, strict=True)):
        row = held.get(wanted) if wanted else None
        if row is None:
            continue
        if row.content_sha256 is None or row.trashed:
            results[n] = 'not_stored'
            continue
        sha = bytes.fromhex(item.sha256)
        stored = _file_of(row, sha)
        if stored is None:
            results[n] = 'different'
        else:
            to_ask.setdefault(stored, []).append(n)
    if to_ask:
        keys = sorted(to_ask)
        for key, present in zip(
            keys, await front.originals_present(project_key, keys), strict=True
        ):
            for n in to_ask[key]:
                results[n] = 'kept' if present is True else 'not_stored'
    return VerifyAnswer(
        items=[VerifyOutcome(ref=i.ref, result=r) for i, r in zip(body.items, results, strict=True)]
    )
