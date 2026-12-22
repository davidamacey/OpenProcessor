"""The location-purge step: bring every stored position of the project within its policy.

The photos' capture rows, a video's own copy of its capture, their effective positions (``photo_state``: in a library a position a person,
an import or a track gave is refolded under the policy), the places computed from them (``photo_places``)
and the positions of the objects seen in videos all follow it. ``drop`` removes the position (latitude, longitude, altitude, accuracy, heading, precision) from
every ``photo_capture`` row; ``store_coarse`` rounds an exact position to the coarse grid and removes
the finer detail; ``store`` changes nothing. The rule is the one ingest applies
(:func:`apply_location_policy`), so a purged row equals what ingest would store under the policy.
The step walks the project's photos in key order, one transaction a page: it locks the page's
photos (so a writer that still holds one has committed before anything is read) and located capture rows, rewrites the ones the policy does not allow through
``store_states(capture=...)`` (the ``located`` count moves with them) and a re-run writes nothing.
At the end of the walk the project's GPS tracks follow the same policy (``drop`` deletes them,
``store_coarse`` thins and rounds them: ``purge_tracks``), and the centres of the graph's places are
removed or rounded the same way. A walk that ends under the settings it started with is
recorded as the machine setting ``location_purged_policy``; while it is not, the places tick starts the step again
(:mod:`src.services.periodic.library_places`). Its record is counts only: no coordinate, image id or path is returned, logged or audited.

Another process may serve the previous policy for up to ``POLICY_CACHE_TTL_S`` after a switch, so
the step waits that long (once per run) before it starts; a photo written by such a process in the
window is then still caught.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Final, NamedTuple

from src.db.repos import (
    graph_entities as graph_repo,
    library_places as places_repo,
    library_videos as videos_repo,
    settings as settings_repo,
    video_track_places as track_places_repo,
)
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_state import is_library, store_photo_states
from src.db.repos.photos import located_captures, photo_page
from src.db.repos.state import store_states
from src.domain.location_policy import capture_row_within, serves_places, serves_towns
from src.services.curation.location_policy_store import POLICY_CACHE_TTL_S
from src.services.library import places, zip_export
from src.services.library.metadata.tracks import purge_tracks
from src.services.sharing import share_zip


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

PURGE_BATCH: Final = 1000
SETTLE_S: Final = POLICY_CACHE_TTL_S + 1


class PageCounts(NamedTuple):
    """What one page did: the last photo key it covered (``None``: the walk is done) and the
    photos whose stored position it changed."""

    last_photo_key: int | None
    updated: int


async def purge_page(
    session: AsyncSession, project_id: uuid.UUID, policy: str, after_photo_key: int
) -> PageCounts:
    """One page of the walk, in the caller's transaction."""
    keys = await photo_page(session, project_id, after_photo_key=after_photo_key, limit=PURGE_BATCH)
    if not keys:
        # the end of the walk: what was worked out from many photos follows them
        await purge_tracks(session, project_id, policy)
        await graph_repo.limit_centres(session, project_id, policy)
        return PageCounts(None, 0)
    await lock_photos(session, keys)
    library = await is_library(session, project_id)
    if library and serves_places(policy):
        await _place_waiting(session, project_id, keys, policy, after_photo_key)
    changed = [
        kept
        for row in await located_captures(session, keys)
        if (kept := capture_row_within(row, policy)) != row
    ]
    if changed:
        await store_states(session, project_id, capture=changed)
    refolded = 0
    if library:
        # a claim's position wins over the capture row, so the photos are folded again under the policy
        refolded = await store_photo_states(session, project_id, keys)
    await _limit_places(session, keys, policy)
    await track_places_repo.limit_positions(session, keys, policy)
    await videos_repo.limit_captures(session, keys, policy)
    return PageCounts(keys[-1], len(changed) + refolded)


async def _place_waiting(
    session: AsyncSession, project_id: uuid.UUID, keys: list[int], policy: str, after_photo_key: int
) -> None:
    """Name the country and region of the page's photos that still wait for their place, while their stored
    positions are exact: a rounded point can lie across a border, and the place job does not read it again."""
    waiting = await places_repo.pending_photos(
        session, project_id, after=after_photo_key, limit=len(keys)
    )
    held = [k for k in waiting if k in set(keys)]
    if not held or (found := await places.versions(session)) is None:
        return
    points_version, analyser_id = found
    await places.place_batch(
        session,
        project_id,
        held,
        policy=policy,
        analyser_id=analyser_id,
        points_version=points_version,
    )


async def _limit_places(session: AsyncSession, keys: list[int], policy: str) -> None:
    """The photos' computed places as ``policy`` allows: none, or no town and no landmark."""
    if not serves_places(policy):
        await places_repo.clear_places(session, keys)
    elif not serves_towns(policy):
        await places_repo.strip_towns(session, keys)


async def delete_zips(project_id: uuid.UUID, project_key: int) -> None:
    """Remove every zip the library holds, a visitor's and the owner's: one made before the change may hold
    exact positions. A front that cannot remove them raises, so the walk is not recorded as done."""
    await share_zip.delete_files(project_id, project_key)
    await zip_export.delete_files(project_id, project_key)


async def record_purged(
    session: AsyncSession, project_id: uuid.UUID, policy: str, revision: int
) -> bool:
    """Record that a whole walk ran under ``policy``, in the caller's transaction; ``False`` (the step stays due)
    when the settings were written since the walk started at ``revision``."""
    row = await settings_repo.get_settings(session, project_id, for_update=True)
    if row is None or (row.location_policy, row.revision) != (policy, revision):
        return False
    await settings_repo.merge_library_keys(
        session, project_id, {'location_purged_policy': policy}, by='location purge'
    )
    return True


async def settle() -> None:
    """Wait for every process's cached policy to be the new one."""
    await asyncio.sleep(SETTLE_S)


__all__ = [
    'PURGE_BATCH',
    'SETTLE_S',
    'PageCounts',
    'delete_zips',
    'purge_page',
    'record_purged',
    'settle',
]
