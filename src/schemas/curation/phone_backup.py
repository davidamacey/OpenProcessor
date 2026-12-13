"""Wire models of the phone's backup checks: the presence check and verify (chapter 16 INTERFACE section 8).

They are in their own file because ``phone`` would pass the size cap otherwise; the ids, the limits and the example
values they share are ``phone``'s. ``present`` of the presence check is a plan, never a proof; ``verify`` is the proof,
and its answers say what the server holds: ``kept``, ``missing``, ``different``, ``not_stored`` or ``processing`` (the
bytes are safe in an accepted upload the server has not finished: the phone neither sends them again nor deletes
anything, and asks again after ``recheck_after_s``).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    IMAGE_ID,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.phone import (
    DEVICE_ID,
    MAX_CHECK_ITEMS,
    MAX_VERIFY_ITEMS,
    SHA256_HEX,
    DeviceId,
    LocalRef,
    Sha256Hex,
)


BackupPresence = Literal['present', 'absent']
VerifyResult = Literal['kept', 'missing', 'different', 'not_stored', 'processing']


class CheckItem(LibraryWire):
    """One asset the phone asks about: its own handle and the id it computed from the file."""

    model_config = example(ref='9d2f6c0a41', image_id=IMAGE_ID)

    ref: LocalRef
    image_id: str


class BackupCheckRequest(LibraryWire):
    """``POST {L}/phone/backup/check``: which of these does the library hold. Planning only."""

    model_config = example(device_id=DEVICE_ID, items=[sample(CheckItem)])

    device_id: DeviceId
    items: list[CheckItem] = Field(min_length=1, max_length=MAX_CHECK_ITEMS)


class CheckResult(LibraryResponse):
    model_config = example(ref='9d2f6c0a41', state='absent')

    ref: str
    state: BackupPresence = Field(
        description='`present` is a plan, never a proof: only verify allows a deletion.'
    )


class BackupCheckAnswer(LibraryResponse):
    model_config = example(items=[sample(CheckResult)])

    items: list[CheckResult]


class VerifyItem(LibraryWire):
    """One asset whose copy the phone wants proved: the SHA-256 of its file."""

    model_config = example(ref='9d2f6c0a41', image_id=IMAGE_ID, sha256=SHA256_HEX)

    ref: LocalRef
    image_id: str
    sha256: Sha256Hex


class VerifyRequest(LibraryWire):
    """``POST {L}/phone/backup/verify``: prove the stored copies before the phone deletes anything."""

    model_config = example(device_id=DEVICE_ID, items=[sample(VerifyItem)])

    device_id: DeviceId
    items: list[VerifyItem] = Field(min_length=1, max_length=MAX_VERIFY_ITEMS)


class VerifyOutcome(LibraryResponse):
    model_config = example(ref='9d2f6c0a41', result='kept', reason=None)

    ref: str
    result: VerifyResult = Field(
        description='`kept`: held, the same bytes, the file is stored. `missing`: not in the library. '
        '`different`: held under this id with other bytes. `not_stored`: held, but not a copy to rely on: its file is not stored, '
        'the photo is in the trash, or the server kept the file and could not store it as a photo (`reason` says why). '
        '`processing`: the server holds the bytes safely and has not finished with them: do not send again, do not delete, '
        'ask again after `recheck_after_s`.'
    )
    reason: str | None = Field(
        max_length=500,
        description='The served sentence for `not_stored` of a file the server could not store, and for `processing` '
        'while it is held up (its photo engine is down, its database busy); null otherwise.',
    )


class VerifyAnswer(LibraryResponse):
    model_config = example(items=[sample(VerifyOutcome)], recheck_after_s=None)

    items: list[VerifyOutcome]
    recheck_after_s: int | None = Field(
        ge=1,
        le=600,
        description='Seconds to wait before verifying again; null when no item is `processing`. Shorter while the '
        'uploads are moving, longer while one is held up.',
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
