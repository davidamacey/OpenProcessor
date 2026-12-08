"""One photo's metadata page: what the file says beside what is served, and what a person changed."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from src.db.repos import library_metadata as repo
from src.db.repos.claims import load_photo_claims
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.capture_metadata import serial_suffix
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import CaptureCorrected, TextSet
from src.domain.location_policy import COARSE_DECIMALS
from src.schemas.curation.library_metadata import KeywordRef, MediaMetadata, OverrideRow
from src.schemas.curation.library_organise import CaptureLocationWire, CaptureWire
from src.services.curation.location_policy_store import read_location_policy


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import Claim

KEYWORD_SOURCES = {'machine': 'file', 'human': 'user'}
"""``membership_state.source`` as the page words it: the file carried it, or a person added it."""


def _iso(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.isoformat()


def _offset(local: dt.datetime | None, utc: dt.datetime | None) -> int | None:
    return None if local is None or utc is None else round((local - utc).total_seconds() / 60)


def _place(
    lat: float | None, lon: float | None, policy: str, *, row: Mapping[str, Any], same: bool
) -> CaptureLocationWire | None:
    """The position as the project's policy serves it: nothing under ``drop``, rounded under
    ``store_coarse``; the file's accuracy, heading and the like only for the file's own position."""
    if lat is None or lon is None or policy == 'drop':
        return None
    if policy == 'store_coarse':
        return CaptureLocationWire(
            latitude=round(lat, COARSE_DECIMALS),
            longitude=round(lon, COARSE_DECIMALS),
            precision='coarse',
        )
    if not same:
        return CaptureLocationWire(latitude=lat, longitude=lon)
    return CaptureLocationWire(
        latitude=lat,
        longitude=lon,
        altitude_m=row['altitude_m'],
        accuracy_m=row['location_accuracy_m'],
        heading_deg=row['heading_deg'],
        precision=row['location_precision'] or 'exact',
        speed_mps=row['gps_speed_mps'],
        direction_ref=row['gps_direction_ref'],
        datum=row['gps_datum'],
    )


def read_wire(row: Mapping[str, Any], policy: str) -> CaptureWire:
    """What the file says: the ``photo_capture`` row."""
    return CaptureWire(
        exif_status=row['exif_status'] or 'unknown',
        parser=row['parser'],
        taken_local=_iso(row['taken_local']),
        taken_utc=_iso(row['taken_utc']),
        offset_minutes=row['offset_minutes'],
        time_source=row['time_source'] or 'none',
        offset_source=row['offset_source'] or 'none',
        time_precision=row['time_precision'],
        camera_make=row['camera_make'],
        camera_model=row['camera_model'],
        lens_model=row['lens_model'],
        focal_length_mm=row['focal_length_mm'],
        focal_length_35mm=row['focal_length_35mm'],
        orientation=row['orientation'],
        location=_place(row['lat'], row['lon'], policy, row=row, same=True),
        has_location=bool(row['has_location']),
        serial_suffix=serial_suffix(row['camera_serial']),
        software=row['software'],
        title=row['title'],
        caption=row['caption'],
        keywords_read=list(row['keywords_read'] or []),
    )


def effective_wire(row: Mapping[str, Any], policy: str, read: CaptureWire) -> CaptureWire:
    """What is served: the file's values with the photo's ``photo_state`` over the time, position,
    title and caption. An offset a person changed says so (``user``)."""
    offset = _offset(row['e_taken_local'], row['e_taken_utc'])
    changed = offset is not None and offset != read.offset_minutes
    same_place = (row['e_lat'], row['e_lon']) == (row['lat'], row['lon'])
    return read.model_copy(
        update={
            'taken_local': _iso(row['e_taken_local']),
            'taken_utc': _iso(row['e_taken_utc']),
            'offset_minutes': offset,
            'time_source': row['e_time_source'] or 'none',
            'offset_source': 'user' if changed else read.offset_source,
            'location': _place(row['e_lat'], row['e_lon'], policy, row=row, same=same_place),
            'has_location': read.has_location or row['e_lat'] is not None,
            'title': row['e_title'],
            'caption': row['e_caption'],
        }
    )


def _decided(live: Sequence[Claim], kind: ClaimKind, has: Callable[[Any], bool]) -> Claim | None:
    return deciding(c for c in live if c.kind is kind and c.op_id is not None and has(c.payload))


def _sets(field: str, payload: Any) -> bool:
    return getattr(payload, field) is not None


def _time_rows(live: Sequence[Claim]) -> list[OverrideRow]:
    claim = _decided(live, ClaimKind.CAPTURE_CORRECTED, lambda p: p.taken_local is not None)
    if claim is None or claim.op_id is None or not isinstance(claim.payload, CaptureCorrected):
        return []
    rows = [
        OverrideRow(field='taken_local', value=_iso(claim.payload.taken_local), op_id=claim.op_id)
    ]
    if claim.payload.offset_minutes is not None:
        rows.append(
            OverrideRow(
                field='offset_minutes', value=claim.payload.offset_minutes, op_id=claim.op_id
            )
        )
    return rows


def _place_rows(live: Sequence[Claim], policy: str) -> list[OverrideRow]:
    claim = _decided(live, ClaimKind.CAPTURE_CORRECTED, lambda p: p.lat is not None)
    if claim is None or claim.op_id is None or not isinstance(claim.payload, CaptureCorrected):
        return []
    lat, lon = claim.payload.lat, claim.payload.lon
    if policy == 'drop' or lat is None or lon is None:
        return []
    if policy == 'store_coarse':
        lat, lon = round(lat, COARSE_DECIMALS), round(lon, COARSE_DECIMALS)
    return [
        OverrideRow(field='latitude', value=lat, op_id=claim.op_id),
        OverrideRow(field='longitude', value=lon, op_id=claim.op_id),
    ]


def _text_rows(live: Sequence[Claim]) -> list[OverrideRow]:
    rows = []
    for name in ('title', 'caption'):
        claim = _decided(live, ClaimKind.TEXT_SET, partial(_sets, name))
        if claim is not None and claim.op_id is not None and isinstance(claim.payload, TextSet):
            rows.append(
                OverrideRow(field=name, value=getattr(claim.payload, name), op_id=claim.op_id)
            )
    return rows


def override_rows(claims: Sequence[Claim], policy: str) -> list[OverrideRow]:
    """One row per field a live claim sets: the deciding claim of that field, with its operation.
    An undone claim is withdrawn, so it is not listed. Positions follow the project's policy."""
    live = split_claims(claims).live
    return [*_time_rows(live), *_place_rows(live, policy), *_text_rows(live)]


async def read_media_metadata(
    session: AsyncSession, project: uuid.UUID, media_id: str
) -> MediaMetadata | None:
    """The page of one photo of the project; ``None`` when it is not there (a malformed id raises
    ``WireIdError``, which the app answers 404)."""
    async with project_tx(session, project):
        keys = await photo_keys_by_image_id(session, project, [media_id])
        if media_id not in keys:
            return None
        photo_key = keys[media_id]
        row = await repo.media_detail(session, photo_key)
        if row is None:
            return None
        claims = (await load_photo_claims(session, [photo_key])).get(photo_key, [])
        keywords = await repo.photo_keywords(session, project, photo_key)
        taken_utc = row['e_taken_utc']
        track = (
            None if taken_utc is None else await repo.covering_track_id(session, project, taken_utc)
        )
    policy, _revision = await read_location_policy()
    read = read_wire(row, policy)
    return MediaMetadata(
        media_id=media_id,
        read=read,
        effective=effective_wire(row, policy, read),
        overrides=override_rows(claims, policy),
        title=row['e_title'],
        caption=row['e_caption'],
        keywords=[
            KeywordRef(keyword_id=k.keyword_id, path=k.path, source=KEYWORD_SOURCES[k.source])
            for k in keywords
        ],
        track_id=track,
    )
