"""The location-purge step: bring every stored position of the project within its policy.

``drop`` removes the position (latitude, longitude, altitude, accuracy, heading, precision) from
every ``photo_capture`` row; ``store_coarse`` rounds an exact position to the coarse grid and removes
the finer detail; ``store`` changes nothing. The rule is the one ingest applies
(:func:`apply_location_policy`), so a purged row equals what ingest would store under the policy.
The step walks the project's photos in key order, one transaction a page: it locks the page's
located capture rows, rewrites the ones the policy does not allow through
``store_states(capture=...)`` (the ``located`` count moves with them) and a re-run writes nothing.
At the end of the walk the project's GPS tracks follow the same policy (``drop`` deletes them,
``store_coarse`` thins and rounds them: ``purge_tracks``). Its record is counts only: no coordinate, image id or path is returned, logged or audited.

Another process may serve the previous policy for up to ``POLICY_CACHE_TTL_S`` after a switch, so
the step waits that long (once per run) before it starts; a photo written by such a process in the
window is then still caught.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from src.db.repos.photos import located_captures, photo_page
from src.db.repos.state import store_states
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.location_policy import apply_location_policy
from src.services.curation.location_policy_store import POLICY_CACHE_TTL_S
from src.services.library.metadata.tracks import purge_tracks


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

PURGE_BATCH: Final = 1000
SETTLE_S: Final = POLICY_CACHE_TTL_S + 1

_POSITION: Final = (
    'lat', 'lon', 'altitude_m', 'location_accuracy_m', 'heading_deg', 'location_precision',
    'gps_speed_mps', 'gps_direction_ref', 'gps_datum',
)  # fmt: skip


class PageCounts(NamedTuple):
    """What one page did: the last photo key it covered (``None``: the walk is done) and the
    capture rows it changed."""

    last_photo_key: int | None
    updated: int


def within_policy(row: dict[str, Any], policy: str) -> dict[str, Any]:
    """``row`` (a located ``photo_capture`` row) with its position as ``policy`` allows."""
    stored = CaptureLocation(
        latitude=row['lat'],
        longitude=row['lon'],
        altitude_m=row['altitude_m'],
        accuracy_m=row['location_accuracy_m'],
        heading_deg=row['heading_deg'],
        precision=row['location_precision'],
        speed_mps=row['gps_speed_mps'],
        direction_ref=row['gps_direction_ref'],
        datum=row['gps_datum'],
    )
    meta = CaptureMetadata(exif_status=row['exif_status'], location=stored)
    place = apply_location_policy(meta, policy).location
    kept = (
        dict.fromkeys(_POSITION)
        if place is None
        else {
            'lat': place.latitude,
            'lon': place.longitude,
            'altitude_m': place.altitude_m,
            'location_accuracy_m': place.accuracy_m,
            'heading_deg': place.heading_deg,
            'location_precision': place.precision,
            'gps_speed_mps': place.speed_mps,
            'gps_direction_ref': place.direction_ref,
            'gps_datum': place.datum,
        }
    )
    return {**row, **kept}


async def purge_page(
    session: AsyncSession, project_id: uuid.UUID, policy: str, after_photo_key: int
) -> PageCounts:
    """One page of the walk, in the caller's transaction."""
    keys = await photo_page(session, project_id, after_photo_key=after_photo_key, limit=PURGE_BATCH)
    if not keys:
        await purge_tracks(
            session, project_id, policy
        )  # the end of the walk: tracks follow the photos
        return PageCounts(None, 0)
    changed = [
        kept
        for row in await located_captures(session, keys)
        if (kept := within_policy(row, policy)) != row
    ]
    if changed:
        await store_states(session, project_id, capture=changed)
    return PageCounts(keys[-1], len(changed))


async def settle() -> None:
    """Wait for every process's cached policy to be the new one."""
    await asyncio.sleep(SETTLE_S)


__all__ = ['PURGE_BATCH', 'SETTLE_S', 'PageCounts', 'purge_page', 'settle', 'within_policy']
