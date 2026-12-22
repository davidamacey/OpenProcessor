"""What a phone asks before and after it uploads: which of its files the library holds (the presence check,
planning only) and whether a stored copy is safe (verify, the only answer that lets the phone delete)
(chapter 16 INTERFACE section 8, items 1 and 4).

``check`` reads ``photos`` by the content id the phone derived from a file (S7, one statement for up to
1,000 ids) and the originals the server has accepted and not stored yet (one more, by set); ``present`` is a plan, never a proof: the content id samples 48 KiB, so two files can share it.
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
  everywhere); or it kept the file and could not store it as a photo (the sentence says why);
- ``processing``: no photo holds those bytes yet, but the server holds them safely in an accepted upload that
  its job has not finished (``phone_uploads``): the phone neither sends them again nor deletes anything, and asks
  again after ``recheck_after_s``.

An accepted upload is found by the bytes' SHA-256 (one read for every item that no photo matched, by set), so a
Live clip whose still is stored is ``processing`` while its own row is live, not ``different``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Protocol

from src.db.repos import phone_devices as repo, phone_uploads as uploads
from src.db.session import project_tx
from src.domain import phone_processing
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.phone_backup import (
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
    from src.schemas.curation.phone_backup import VerifyItem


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
    wanted = sorted({a for a in asked if a})
    async with project_tx(session, project):
        held = await repo.present_image_ids(session, project, wanted)
        held |= await uploads.live_original_ids(session, project, wanted)
    return BackupCheckAnswer(
        items=[
            CheckResult(ref=i.ref, state='present' if a in held else 'absent')
            for i, a in zip(body.items, asked, strict=True)
        ]
    )


def file_of(row: repo.VerifyRow, sha: bytes) -> str | None:
    """The key of the file of ``row`` whose bytes are ``sha``: the original, else one of its members (a Live
    clip, an edit and its recipe are verified under the photo's image id, each with its own SHA-256); ``None`` when
    none has those bytes."""
    if row.content_sha256 == sha:
        return row.storage_key
    return next((c.storage_key for c in row.members if c.content_sha256 == sha), None)


def _classify(
    items: Sequence[VerifyItem],
    asked: Sequence[uuid.UUID | None],
    held: dict[uuid.UUID, repo.VerifyRow],
) -> tuple[list[VerifyResult], dict[str, list[int]], list[int]]:
    """The first verdict of each item from the photos alone: the results, the stored files still to ask the front
    about (key to item positions), and the positions no photo holds the bytes of (a candidate of an accepted upload)."""
    results: list[VerifyResult] = ['missing'] * len(items)
    to_ask: dict[str, list[int]] = {}
    unmatched: list[int] = []
    for n, (item, wanted) in enumerate(zip(items, asked, strict=True)):
        row = held.get(wanted) if wanted else None
        if row is None:
            unmatched.append(n)
            continue
        if row.content_sha256 is None or row.trashed:
            results[n] = 'not_stored'
            continue
        stored = file_of(row, bytes.fromhex(item.sha256))
        if stored is None:
            results[n] = 'different'
            unmatched.append(n)
        else:
            to_ask.setdefault(stored, []).append(n)
    return results, to_ask, unmatched


def _from_uploads(
    results: list[VerifyResult],
    reasons: dict[int, str],
    items: Sequence[VerifyItem],
    unmatched: Sequence[int],
    held: dict[bytes, list[uploads.UploadRow]],
) -> None:
    """Settle the items no photo matched by the accepted upload that holds their bytes: a live row is ``processing``
    (its note, when the row is held up), a failed one ``not_stored`` with its sentence; no row leaves the answer."""
    for n in unmatched:
        rows = held.get(bytes.fromhex(items[n].sha256), [])
        live = next((r for r in rows if r.state != uploads.FAILED), None)
        if live is not None:
            results[n] = 'processing'
            if live.state == uploads.QUEUED and live.last_error_message:
                reasons[n] = live.last_error_message
        elif rows:
            results[n] = 'not_stored'
            if rows[0].last_error_message:
                reasons[n] = rows[0].last_error_message


def _recheck_after(results: Sequence[VerifyResult], reasons: dict[int, str]) -> int | None:
    """When to ask again: nothing is processing, none; one is held up, the long wait; else the short one."""
    moving = [n for n, r in enumerate(results) if r == 'processing']
    if not moving:
        return None
    held_up = any(n in reasons for n in moving)
    return phone_processing.RECHECK_HELD_S if held_up else phone_processing.RECHECK_MOVING_S


async def verify(
    session: AsyncSession,
    project: uuid.UUID,
    project_key: int,
    caller: devices.DeviceCaller,
    body: VerifyRequest,
    front: OriginalsFront,
) -> VerifyAnswer:
    """Prove the stored copies (S9, then the front's ``originals_present`` outside the session).

    One read of the photos and one of the accepted uploads (by the SHA-256 of every item no photo matched) are the
    only reads of the database, whatever the number of items."""
    await _require_device(session, project, body.device_id, caller)
    asked = [_uuid_of(i.image_id) for i in body.items]
    async with project_tx(session, project):
        held = await repo.verify_rows(session, project, sorted({a for a in asked if a}))
        results, to_ask, unmatched = _classify(body.items, asked, held)
        accepted = await uploads.by_content(
            session, project, sorted({bytes.fromhex(body.items[n].sha256) for n in unmatched})
        )
    reasons: dict[int, str] = {}
    _from_uploads(results, reasons, body.items, unmatched, accepted)
    if to_ask:
        keys = sorted(to_ask)
        for key, present in zip(
            keys, await front.originals_present(project_key, keys), strict=True
        ):
            for n in to_ask[key]:
                results[n] = 'kept' if present is True else 'not_stored'
    return VerifyAnswer(
        items=[
            VerifyOutcome(ref=i.ref, result=r, reason=reasons.get(n))
            for n, (i, r) in enumerate(zip(body.items, results, strict=True))
        ],
        recheck_after_s=_recheck_after(results, reasons),
    )
