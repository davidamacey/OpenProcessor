"""The capture step: each stored image's capture metadata into the images and items indexes.

Images the 0.6.0 upgrade carried over, and images whose ingest-time read failed (a reader outage
leaves no parser stamp), have no `capture.parser`. The step asks the front's `capture` call for
each such file once, in one call per page (a missing file is counted, not
failed), stores the `capture` block under the project's location policy, and copies
`capture_taken_local` / `capture_taken_utc` onto the image's items in one `update_by_query` per
page. It writes nothing for an image that already has a parser stamp, so a re-run is a no-op. A
run of outage items from the front ends the step with an error rather than counting every file
unknown.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients import photo_path
from src.clients.curation_opensearch.capture_fields import capture_image_block, capture_item_fields
from src.clients.photo_path import PhotoPathError, UnservablePathError, file_key
from src.config.curation_accessors import images_index, items_index
from src.db.repos.analysers import get_or_create_analyser
from src.domain.capture_metadata import PARSER_VERSION
from src.domain.location_policy import apply_location_policy


if TYPE_CHECKING:
    from collections.abc import Sequence

    from opensearchpy import AsyncOpenSearch
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.capture_metadata import CaptureMetadata

#: Consecutive outage items after which the step stops: the reader is down, not the files.
MAX_CONSECUTIVE_OUTAGES = 3
#: The ``failed`` item details the front gives a reader that is down or full (not the file).
_OUTAGE_DETAILS = frozenset({'unavailable', 'busy'})

_FILL_IMAGE = (
    'if (ctx._source.capture == null || ctx._source.capture.parser == null) '
    "{ ctx._source.capture = params.capture } else { ctx.op = 'noop' }"
)
_COPY_TO_ITEMS = (
    'def f = params.by_image.get(ctx._source.image_id); '
    "if (f == null) { ctx.op = 'noop' } "
    'else { for (e in f.entrySet()) { ctx._source[e.getKey()] = e.getValue() } }'
)


#: The capture reader as an analyser: ``PARSER_VERSION`` is ``<name>@<version>``.
CAPTURE_PARSER_NAME, _, CAPTURE_PARSER_VERSION = PARSER_VERSION.partition('@')


async def capture_analyser(session: AsyncSession) -> int:
    """The analyser a ``photo_capture`` row and its ledger entry name: the front's capture reader."""
    return await get_or_create_analyser(
        session, kind='capture_parser', name=CAPTURE_PARSER_NAME, version=CAPTURE_PARSER_VERSION,
        params={},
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
    }


class CaptureOutageError(RuntimeError):
    """The front's capture reader failed :data:`MAX_CONSECUTIVE_OUTAGES` photos in a row."""


class CaptureWriteError(RuntimeError):
    """The images index refused part of a capture write (a deleted image, 404, is not one)."""


@dataclass
class CaptureCounts:
    recorded: int = 0
    already: int = 0
    missing: int = 0
    unreadable: int = 0

    def add(self, other: CaptureCounts) -> None:
        self.recorded += other.recorded
        self.already += other.already
        self.missing += other.missing
        self.unreadable += other.unreadable

    def as_dict(self) -> dict[str, int]:
        return {f'capture_{k}': v for k, v in self.__dict__.items()}


async def _write_images(client: AsyncOpenSearch, blocks: dict[str, dict[str, Any]]) -> None:
    body: list[dict[str, Any]] = []
    for image_id, block in blocks.items():
        body.append({'update': {'_index': images_index(), '_id': image_id}})
        body.append(
            {
                'script': {
                    'lang': 'painless',
                    'source': _FILL_IMAGE,
                    'params': {'capture': block},
                }
            }
        )
    resp = await client.bulk(body=body, refresh=False)
    failed = [
        row['update']
        for row in resp.get('items', [])
        if row['update'].get('status', 200) >= 300 and row['update'].get('status') != 404
    ]
    if failed:
        msg = f'capture write refused for {len(failed)} images'
        raise CaptureWriteError(msg)


async def _copy_to_items(client: AsyncOpenSearch, by_image: dict[str, dict[str, Any]]) -> None:
    await client.update_by_query(
        index=items_index(),
        body={
            'query': {'terms': {'image_id': list(by_image)}},
            'script': {
                'lang': 'painless',
                'source': _COPY_TO_ITEMS,
                'params': {'by_image': by_image},
            },
        },
        conflicts='proceed',
        refresh=False,
    )


def _is_outage(answer: PhotoPathError) -> bool:
    """The front's item error for a reader that is down or full, not for the file."""
    return answer.kind == 'failed' and answer.detail in _OUTAGE_DETAILS


async def _read_captures(
    unstamped: Sequence[tuple[str, str]],
) -> list[CaptureMetadata | PhotoPathError]:
    """The front's answer for each ``(image_id, path)``, in order (the client splits a long list
    into calls of at most :data:`photo_path.MAX_ITEMS`). A path no root holds is a missing file."""
    keys: list[str] = []
    answers: dict[int, CaptureMetadata | PhotoPathError] = {}
    slots: list[int] = []
    for n, (_image_id, path) in enumerate(unstamped):
        try:
            keys.append(file_key(path))
            slots.append(n)
        except UnservablePathError as exc:
            answers[n] = PhotoPathError(path, 'not_found', str(exc))
    client = photo_path.get_photo_path_client()
    if keys:
        got = await client.capture(keys)
        answers.update(zip(slots, got, strict=True))
    return [answers[n] for n in range(len(unstamped))]


async def record_captures(
    client: AsyncOpenSearch, policy: str, images: Sequence[tuple[str, str, bool]]
) -> CaptureCounts:
    """Record the capture of ``images`` (``(image_id, image_path, has_parser_stamp)``) of one page."""
    counts = CaptureCounts()
    blocks: dict[str, dict[str, Any]] = {}
    item_fields: dict[str, dict[str, Any]] = {}
    unstamped = [(image_id, path) for image_id, path, stamped in images if not stamped]
    counts.already += len(images) - len(unstamped)
    outages = 0
    answers = await _read_captures(unstamped) if unstamped else []
    for (image_id, _path), answer in zip(unstamped, answers, strict=True):
        if isinstance(answer, PhotoPathError):
            if answer.kind == 'not_found':
                counts.missing += 1
                outages = 0
                continue
            counts.unreadable += 1
            outages = outages + 1 if _is_outage(answer) else 0
            if outages >= MAX_CONSECUTIVE_OUTAGES:
                msg = f'the capture reader is down: {answer.kind} ({answer.detail})'
                raise CaptureOutageError(msg)
            continue
        outages = 0
        blocks[image_id] = capture_image_block(apply_location_policy(answer, policy))
        if fields := capture_item_fields(answer):
            item_fields[image_id] = fields
    if blocks:
        await _write_images(client, blocks)
        counts.recorded += len(blocks)
    if item_fields:
        await _copy_to_items(client, item_fields)
    return counts


__all__ = [
    'CAPTURE_PARSER_NAME',
    'CAPTURE_PARSER_VERSION',
    'MAX_CONSECUTIVE_OUTAGES',
    'CaptureCounts',
    'CaptureOutageError',
    'CaptureWriteError',
    'capture_analyser',
    'capture_row',
    'record_captures',
]
