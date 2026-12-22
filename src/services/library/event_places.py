"""The events and the location policy: what may be named now, and when the events are to be cut again.

A stored event or trip keeps the label it was cut with. After the policy is tightened the events tick starts one full
build, once the location purge is recorded and every place is computed again, and the build records the policy it cut
under (the machine setting ``events_cut_policy``, cleared by every write of the policy). Every function takes a
session already inside ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_places as places_repo, settings as settings_repo
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, purge_due
from src.domain.place_names import PlaceNames, place_names
from src.services.library import settings as library_settings


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

CUT_KEY = 'events_cut_policy'
BY = 'events build'


@dataclass(frozen=True)
class CutState:
    """The policy to cut under, and where the last cut stands against it."""

    policy: str
    revision: int
    stale: bool
    """The policy was tightened and the events were not cut under it."""
    settled: bool
    """A stale cut can be made again for good: the purge is recorded and no place waits to be computed."""


async def names_now(session: AsyncSession, project: uuid.UUID) -> PlaceNames:
    """What may be named, from the settings row as this transaction reads it."""
    row = await settings_repo.get_settings(session, project)
    if row is None:
        return place_names(DEFAULT_LOCATION_POLICY, None)
    return place_names(row.location_policy, library_settings.row_values(row).events_cut_policy)


async def cut_state(session: AsyncSession, project: uuid.UUID) -> CutState:
    """The :class:`CutState` of the project."""
    row = await settings_repo.get_settings(session, project)
    if row is None:
        return CutState(DEFAULT_LOCATION_POLICY, 0, stale=False, settled=False)
    values = library_settings.row_values(row)
    policy = row.location_policy
    stale = policy not in ('store', values.events_cut_policy)
    settled = (
        stale
        and not purge_due(policy, values.location_purged_policy)
        and await _places_computed(session, project)
    )
    return CutState(policy, row.revision, stale, settled)


async def _places_computed(session: AsyncSession, project: uuid.UUID) -> bool:
    """No photo waits for its place; with no towns data set the rows stay open for ever, so they are not waited
    for."""
    if not await places_repo.pending_photos(session, project, after=0, limit=1):
        return True
    return await places_repo.dataset_version(session) is None


async def record_cut(session: AsyncSession, project: uuid.UUID, cut: CutState) -> bool:
    """Record that a whole build ran under ``cut``; ``False`` when the settings were written since it started."""
    row = await settings_repo.get_settings(session, project, for_update=True)
    if row is None or (row.location_policy, row.revision) != (cut.policy, cut.revision):
        return False
    await settings_repo.merge_library_keys(session, project, {CUT_KEY: cut.policy}, by=BY)
    return True
