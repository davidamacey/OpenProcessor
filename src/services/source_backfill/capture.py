"""The capture step: each stored photo's capture data into the record (``photo_capture``).

Photos whose ingest-time read failed (a reader outage leaves the ``capture_parser`` ledger entry
``failed``) or that have no entry at all are the step's work list (``photos_needing``). The step asks
the front's ``capture`` call for each such file once, in one call per page, and stores the row under
the project's location policy through ``store_states(capture=...)`` with its ledger entry, so a
re-run finds nothing to do. A file the front cannot find or read is counted and its entry says why.
A run of outage items from the front ends the step with an error rather than counting every file
unreadable. The front call runs between two transactions, never inside one.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients import photo_path
from src.clients.photo_path_errors import PhotoPathError
from src.db.repos.analysers import (
    LedgerEntry,
    get_or_create_analyser,
    photos_needing,
    record_ledger,
)
from src.db.repos.photos import load_photos
from src.db.repos.state import store_states
from src.domain.capture_metadata import PARSER_VERSION
from src.domain.location_policy import apply_location_policy
from src.services.record.person_capture import keep_person_set


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.capture_metadata import CaptureMetadata

#: Photos per page of the walk (one front call and one write per page).
PAGE = 200
#: Consecutive outage items after which the step stops: the reader is down, not the files.
MAX_CONSECUTIVE_OUTAGES = 3
#: The ``failed`` item details the front gives a reader that is down or full (not the file).
_OUTAGE_DETAILS = frozenset({'unavailable', 'busy'})
#: The ledger reason of a read the front could not make for a reason of its own.
OUTAGE_REASON = 'unavailable'
KIND = 'capture_parser'

#: The capture reader as an analyser: ``PARSER_VERSION`` is ``<name>@<version>``.
CAPTURE_PARSER_NAME, _, CAPTURE_PARSER_VERSION = PARSER_VERSION.partition('@')


async def capture_analyser(session: AsyncSession) -> int:
    """The analyser a ``photo_capture`` row and its ledger entry name: the front's capture reader."""
    return await get_or_create_analyser(
        session, kind=KIND, name=CAPTURE_PARSER_NAME, version=CAPTURE_PARSER_VERSION, params={},
    )  # fmt: skip


def _naive(text: str | None) -> dt.datetime | None:
    return None if text is None else dt.datetime.fromisoformat(text)


def capture_row(
    meta: CaptureMetadata, policy: str, *, photo_key: int, analyser_id: int
) -> dict[str, Any]:
    """The ``photo_capture`` row of one photo's capture read, its position kept only as the
    project's location ``policy`` allows (:func:`apply_location_policy`); ``has_location`` says
    the file had a fix either way."""
    kept = apply_location_policy(meta, policy)
    place = kept.location
    return {
        'photo_key': photo_key,
        'analyser_id': analyser_id,
        'taken_local': _naive(kept.taken_local),
        'taken_utc': _naive(kept.taken_utc),
        'offset_minutes': kept.offset_minutes,
        'time_source': kept.time_source,
        'offset_source': kept.offset_source,
        'time_precision': kept.time_precision,
        'camera_make': kept.camera_make,
        'camera_model': kept.camera_model,
        'lens_model': kept.lens_model,
        'focal_length_mm': kept.focal_length_mm,
        'focal_length_35mm': kept.focal_length_35mm,
        'orientation': kept.orientation,
        'exif_status': kept.exif_status,
        'has_location': kept.has_location,
        'lat': None if place is None else place.latitude,
        'lon': None if place is None else place.longitude,
        'altitude_m': None if place is None else place.altitude_m,
        'location_accuracy_m': None if place is None else place.accuracy_m,
        'heading_deg': None if place is None else place.heading_deg,
        'location_precision': None if place is None else place.precision,
        'burst_id': None,
        'camera_serial': kept.camera_serial,
        'software': kept.software,
        'title': kept.title,
        'caption': kept.caption,
        'keywords_read': list(kept.keywords_read) or None,
        'gps_speed_mps': None if place is None else place.speed_mps,
        'gps_direction_ref': None if place is None else place.direction_ref,
        'gps_datum': None if place is None else place.datum,
        'projection': kept.projection,
        'content_identifier': kept.content_identifier,
        'hdr_kind': kept.hdr_kind,
    }


class CaptureOutageError(RuntimeError):
    """The front's capture reader failed :data:`MAX_CONSECUTIVE_OUTAGES` photos in a row."""


@dataclass
class CaptureCounts:
    recorded: int = 0
    missing: int = 0
    unreadable: int = 0

    def add(self, other: CaptureCounts) -> None:
        self.recorded += other.recorded
        self.missing += other.missing
        self.unreadable += other.unreadable

    def as_dict(self) -> dict[str, int]:
        return {f'capture_{k}': v for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class CaptureWrites:
    """What one page stores: the capture rows and the ledger entries, and its counts."""

    rows: list[dict[str, Any]]
    ledger: list[LedgerEntry]
    counts: CaptureCounts


async def capture_page(
    session: AsyncSession, project_id: uuid.UUID, reader: int, after_photo_key: int
) -> list[tuple[int, str]]:
    """``(photo_key, storage_key)`` of the next page of the work list, in key order."""
    keys = await photos_needing(
        session, project_id, kind=KIND, analyser_id=reader, after_photo_key=after_photo_key,
        limit=PAGE,
    )  # fmt: skip
    return [(p.photo_key, p.storage_key) for p in await load_photos(session, project_id, keys)]


async def read_captures(
    photos: Sequence[tuple[int, str]],
) -> list[CaptureMetadata | PhotoPathError]:
    """The front's answer for each photo of the page, in order (the client splits a long list into
    calls of at most :data:`photo_path.MAX_ITEMS`)."""
    if not photos:
        return []
    return list(await photo_path.get_photo_path_client().capture([key for _, key in photos]))


def _is_outage(answer: PhotoPathError) -> bool:
    """The front's item error for a reader that is down or full, not for the file."""
    return answer.kind == 'failed' and answer.detail in _OUTAGE_DETAILS


def capture_writes(
    policy: str,
    reader: int,
    photos: Sequence[tuple[int, str]],
    answers: Sequence[CaptureMetadata | PhotoPathError],
) -> CaptureWrites:
    """The rows and ledger entries of one page; raises :class:`CaptureOutageError` on a run of
    outage items, before anything of the page is written."""
    counts = CaptureCounts()
    rows: list[dict[str, Any]] = []
    ledger: list[LedgerEntry] = []
    outages = 0
    for (photo_key, _key), answer in zip(photos, answers, strict=True):
        if not isinstance(answer, PhotoPathError):
            outages = 0
            rows.append(capture_row(answer, policy, photo_key=photo_key, analyser_id=reader))
            ledger.append(LedgerEntry(photo_key, KIND, reader, 'done'))
            continue
        if answer.kind == 'not_found':
            counts.missing += 1
            outages = 0
            ledger.append(LedgerEntry(photo_key, KIND, reader, 'failed', 'not_found'))
            continue
        counts.unreadable += 1
        outage = _is_outage(answer)
        outages = outages + 1 if outage else 0
        if outages >= MAX_CONSECUTIVE_OUTAGES:
            msg = f'the capture reader is down: {answer.kind} ({answer.detail})'
            raise CaptureOutageError(msg)
        reason = OUTAGE_REASON if outage else answer.kind
        ledger.append(LedgerEntry(photo_key, KIND, reader, 'failed', reason))
    counts.recorded = len(rows)
    return CaptureWrites(rows, ledger, counts)


async def store_captures(
    session: AsyncSession, project_id: uuid.UUID, writes: CaptureWrites, policy: str
) -> CaptureCounts:
    """Store one page's capture rows (the ``located`` count moves with them) and its ledger. A field a
    person set on a project's photo stays (:func:`keep_person_set`)."""
    if writes.rows:
        rows = await keep_person_set(session, project_id, writes.rows, policy=policy)
        await store_states(session, project_id, capture=rows)
    if writes.ledger:
        await record_ledger(session, project_id, writes.ledger)
    return writes.counts


__all__ = [
    'CAPTURE_PARSER_NAME',
    'CAPTURE_PARSER_VERSION',
    'MAX_CONSECUTIVE_OUTAGES',
    'PAGE',
    'CaptureCounts',
    'CaptureOutageError',
    'CaptureWrites',
    'capture_analyser',
    'capture_page',
    'capture_row',
    'capture_writes',
    'read_captures',
    'store_captures',
]
