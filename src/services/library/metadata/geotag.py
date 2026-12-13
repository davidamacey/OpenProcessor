"""Geotagging photos from a stored GPS track, by ExifTool's documented rule.

For a photo with no position and a UTC time, the camera time is the UTC time plus the camera's clock
offset. With the track's fixes just before and just after that time: when both exist and are at most
``GeoMaxIntSecs`` apart the position is the linear interpolation between them; otherwise the nearest
fix is taken when the time is within ``GeoMaxExtSecs`` of it, else the photo stays unplaced. Both
limits default to 1800 s, ExifTool's defaults (https://exiftool.org/geotag.html). ExifTool's own
``-geotag`` writes files, so the rule runs on the stored points; the claims are ``capture_corrected``
with ``location_source`` ``gpx`` (one operation ``gpx_geotag``, undone like any edit).

One statement reads the fixes of a chunk of up to 1,000 photos (two ``LATERAL`` probes of
``ix_media_track_points_time`` per photo). A photo that has a position is never touched: the
statement reads ``photo_state`` after the chunk's photos are locked.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.params import chunked
from src.db.repos import library_metadata as repo
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_reads import pin_image_ids
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_library_meta import place_corrected
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_metadata import (
    GeotagRequest,
    MediaSelection,
    MetadataOpResponse,
    OpSample,
)
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.metadata import batch_edit, edits, selection
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.tasks.runtime.context import JobContext

GEO_MAX_INT_SECS = 1800
GEO_MAX_EXT_SECS = 1800
JOB_KIND = 'library_gpx_geotag'


@dataclass(frozen=True)
class Fix:
    t: dt.datetime
    lat: float
    lon: float
    alt: float | None


def position_at(
    t: dt.datetime,
    before: Fix | None,
    after: Fix | None,
    *,
    max_int_secs: int = GEO_MAX_INT_SECS,
    max_ext_secs: int = GEO_MAX_EXT_SECS,
) -> tuple[float, float, float | None] | None:
    """The position at ``t`` between the fixes just before and just after it, or ``None``."""
    if before is not None and after is not None:
        span = (after.t - before.t).total_seconds()
        if span <= max_int_secs:
            share = 0.0 if span == 0 else (t - before.t).total_seconds() / span
            alt = (
                None
                if before.alt is None or after.alt is None
                else before.alt + (after.alt - before.alt) * share
            )
            return (
                before.lat + (after.lat - before.lat) * share,
                before.lon + (after.lon - before.lon) * share,
                alt,
            )
    near = [(abs((f.t - t).total_seconds()), f) for f in (before, after) if f is not None]
    if not near:
        return None
    gap, fix = min(near, key=lambda pair: pair[0])
    return (fix.lat, fix.lon, fix.alt) if gap <= max_ext_secs else None


def _fix(row: Mapping[str, Any], side: str) -> Fix | None:
    t = row[f'{side}_t']
    return None if t is None else Fix(t, row[f'{side}_lat'], row[f'{side}_lon'], row[f'{side}_alt'])


def placed(
    rows: Mapping[int, Mapping[str, Any]], policy: str
) -> dict[int, tuple[float, float, float | None]]:
    """The position each photo of ``rows`` (:func:`~src.db.repos.library_metadata.fixes_around`) gets
    under ``policy``; a photo no fix reaches is left out."""
    out = {}
    for key, row in rows.items():
        found = position_at(row['t'], _fix(row, 'b'), _fix(row, 'a'))
        if found is not None:
            out[key] = edits.apply_policy(policy, *found)
    return out


async def _load(
    session: AsyncSession, track_key: int, offset: int, policy: str, page: list[int]
) -> dict[int, tuple[float, float, float | None]]:
    await lock_photos(session, page)
    return placed(await repo.fixes_around(session, track_key, offset, page), policy)


def _claims(
    found: Mapping[int, tuple[float, float, float | None]], page: Sequence[int], op_id: str
) -> list[ClaimDraft]:
    return [
        place_corrected(
            k, lat=found[k][0], lon=found[k][1], altitude_m=found[k][2], source='gpx', op_id=op_id
        )
        for k in page
        if k in found
    ]


async def _write(
    project: uuid.UUID,
    track_key: int,
    offset: int,
    policy: str,
    keys: Sequence[int],
    op_id: uuid.UUID | None,
) -> edits.EditOutcome:
    async def load(session: AsyncSession, page: list[int]) -> Mapping[int, Any]:
        return await _load(session, track_key, offset, policy, page)

    return await edits.run_photo_edit(
        project,
        kind='gpx_geotag',
        params=_params(track_key, offset),
        photo_keys=keys,
        build_for=edits.paged_builder_for(keys, load, _claims),
        op_id=op_id,
    )


def _params(track_key: int, offset: int) -> dict[str, Any]:
    return {'track_key': track_key, 'camera_offset_minutes': offset}


async def _candidates(
    session: AsyncSession,
    project: uuid.UUID,
    span: repo.TrackSpan,
    media: MediaSelection | None,
    offset: int,
    *,
    max_key: int | None = None,
) -> list[int]:
    """The photos a geotag looks at: the selection's, or every unplaced photo whose camera time is
    on the track or within ``GeoMaxExtSecs`` of it."""
    if media is not None:
        keys, _missing = await selection.resolve_media(
            session, project, selection.target_of(media, max_key=max_key)
        )
        return keys
    reach = dt.timedelta(seconds=GEO_MAX_EXT_SECS)
    return await repo.unlocated_in_span(
        session, project, span.start_utc - reach, span.end_utc + reach, offset
    )


async def _span(session: AsyncSession, project: uuid.UUID, track_id: str) -> repo.TrackSpan:
    wanted = parse_dashed(track_id)
    found = None if wanted is None else await repo.track_span(session, project, wanted)
    if found is None:
        raise rejection(404, 'not_found', f'no track {track_id!r} in this library')
    return found


async def _dry_run(
    session: AsyncSession, track_key: int, offset: int, policy: str, keys: Sequence[int]
) -> MetadataOpResponse:
    found: dict[int, tuple[float, float, float | None]] = {}
    for page in chunked(sorted(set(keys)), 1, cap=human.CHUNK):
        found |= await _load(session, track_key, offset, policy, page)
    shown = sorted(found)[: batch_edit.SAMPLE_MAX]
    ids = await pin_image_ids(session, shown)
    samples = [
        OpSample(
            media_id=ids[k],
            before={'lat': None, 'lon': None},
            after={'lat': found[k][0], 'lon': found[k][1]},
        )
        for k in shown
    ]
    return MetadataOpResponse(
        dry_run=True, n_media=len(found), samples=samples, op_id=None, job_id=None
    )


async def run_geotag(
    session: AsyncSession, project: uuid.UUID, track_id: str, request: GeotagRequest
) -> MetadataOpResponse:
    """Dry-run, apply or queue a geotag of the photos from the track. ``session`` has no transaction
    open. Raises ``RequestRejectedError``: 404 for a track the project does not have, 409
    ``location_forbidden`` under the ``drop`` policy."""
    policy, _revision = await read_location_policy(fresh=True)
    edits.apply_policy(policy, 0.0, 0.0, None)
    offset = request.camera_offset_minutes
    async with project_tx(session, project):
        span = await _span(session, project, track_id)
        keys = await _candidates(session, project, span, request.selection, offset)
        if request.dry_run:
            return await _dry_run(session, span.track_key, offset, policy, keys)
        watermark = await query.selection_watermark(session, project)
    if len(keys) > batch_edit.INLINE_MAX:
        started = await start_job(
            session,
            JOB_KIND,
            project,
            params={
                'track_id': track_id,
                'camera_offset_minutes': offset,
                'selection': None
                if request.selection is None
                else request.selection.model_dump(mode='json'),
                'max_key': watermark,
            },
        )
        return MetadataOpResponse(
            dry_run=False, n_media=len(keys), samples=[], op_id=None, job_id=str(started.job.id)
        )
    if not keys:
        return MetadataOpResponse(dry_run=False, n_media=0, samples=[], op_id=None, job_id=None)
    outcome = await _write(project, span.track_key, offset, policy, keys, None)
    return MetadataOpResponse(
        dry_run=False, n_media=outcome.written, samples=[], op_id=outcome.op_id, job_id=None
    )


async def run_geotag_job(ctx: JobContext) -> dict[str, Any]:
    """``library_gpx_geotag``: the operation is opened once and written in chunks, resumable."""
    async with bound_job_project(ctx) as project:
        params = ctx.params
        policy, _revision = await read_location_policy(fresh=True)
        media = (
            None
            if params['selection'] is None
            else MediaSelection.model_validate(params['selection'])
        )
        offset = params['camera_offset_minutes']
        async with async_session_factory()() as session, project_tx(session, project):
            span = await _span(session, project, params['track_id'])
            keys = await _candidates(
                session, project, span, media, offset, max_key=params['max_key']
            )

        async def write(op_id: uuid.UUID) -> edits.EditOutcome:
            return await _write(project, span.track_key, offset, policy, keys, op_id)

        return await batch_edit.run_operation_job(
            ctx, project, 'gpx_geotag', _params(span.track_key, offset), write, len(keys)
        )
