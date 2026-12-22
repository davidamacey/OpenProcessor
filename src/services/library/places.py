"""The place job (``library_places``): the place of every photo whose position was set, moved or
removed, from the GeoNames data set in ``geo_places`` and no network call.

Work list: the open ``geocoder`` ledger rows of the bound library. Every writer of an effective
position (:func:`src.db.repos.photo_state.store_photo_states`: ingest, a location edit, a track
geotag, a location purge) opens one in its own transaction; the tick (``periodic.library_places``)
starts this job where any is open. A batch is one transaction: the photos are locked (rank 5), their
positions read, the nearest towns found in one statement, ``photo_places`` written or cleared and the
ledger rows closed, so a position that changes meanwhile reopens its row and is not lost. When the
points-of-interest data set is loaded (``geo_points``), the nearest landmark within
:data:`src.domain.points_of_interest.MAX_DISTANCE_M` is found in the same batch (PL1) and kept as
``photo_places.point_gers_id`` (the landmark's stable id, so a reinstalled data set keeps it); a re-run after a new towns or points version replaces it.

The location policy (``src/domain/location_policy.py``), read in each batch's transaction after its photos are
locked (so a batch never writes a place under a policy older than a purge of the same photos): ``drop`` writes no
place and clears any;
``store_coarse`` keeps country, first and second level only (no town, no ``geonames_id``, no landmark) and
so names no more than the rounded coordinate already shows; ``store`` keeps the town and the landmark. A position with
no town within :data:`MAX_KM` (Antarctica, Greenland's ice, the outback) is placed by the country
outline it lies in, with that country only: no region, no town, no ``geonames_id``, under ``store`` and
``store_coarse`` alike. A position in no outline (open sea) has no place row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos import (
    library_places as repo,
    library_points as points_repo,
    settings as settings_repo,
)
from src.db.repos.analysers import LedgerEntry, geocoder_analyser, record_ledger
from src.db.repos.photo_locks import lock_photos
from src.domain import points_of_interest as poi
from src.services.jobs.bound import bound_job_project


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from src.tasks.runtime.context import JobContext

BATCH = 1_000
MAX_RESTARTS = 3
"""How often one run starts again because the points data set was replaced under it, before it ends and leaves
the rows open for the next tick."""
MAX_KM = 100.0
"""How far the nearest town may be: beyond it the position names no place."""


class PointsChangedError(Exception):
    """The points-of-interest data set was replaced (or first loaded) while a batch ran: its reads are of
    another set than the analyser it would close its ledger rows under, so it wrote nothing."""


def _country_row(photo_key: int, analyser_id: int, country: str) -> dict[str, Any]:
    return {
        'photo_key': photo_key,
        'analyser_id': analyser_id,
        'geonames_id': None,
        'country_code': country,
        'admin1': None,
        'admin2': None,
        'locality': None,
        'point_gers_id': None,
    }


def place_row(
    photo_key: int,
    analyser_id: int,
    found: repo.NearestPlace | None,
    policy: str,
    country: str | None = None,
    point: repo.NearestPoint | None = None,
) -> dict[str, Any] | None:
    """The ``photo_places`` row of a photo under ``policy``, or ``None`` when it has no place.

    ``found`` is the nearest town; ``country`` the country outline the position lies in, used only
    when no town is within :data:`MAX_KM`; ``point`` the nearest landmark, kept only under ``store``."""
    if policy == 'drop':
        return None
    point_gers_id = point.gers_id if policy == 'store' and point is not None else None
    if found is None or found.km > MAX_KM:
        if country is None:
            return None
        return {**_country_row(photo_key, analyser_id, country), 'point_gers_id': point_gers_id}
    coarse = policy != 'store'
    return {
        'photo_key': photo_key,
        'analyser_id': analyser_id,
        'geonames_id': None if coarse else found.geonames_id,
        'country_code': found.country_code,
        'admin1': found.admin1_code,
        'admin2': found.admin2_name,
        'locality': None if coarse else found.name,
        'point_gers_id': point_gers_id,
    }


async def place_batch(
    session: Any,
    project: uuid.UUID,
    keys: list[int],
    *,
    policy: str,
    analyser_id: int,
    points_version: str | None = None,
) -> Mapping[str, int]:
    """Compute and write the places of ``keys`` in the caller's transaction and close their ledger
    rows; the counts of rows ``placed`` and ``cleared``. ``points_version`` is the points data set the job
    started with (``None``: none loaded): the loaded version is read again after the reads and before the
    writes, and a different one raises :class:`PointsChangedError` with nothing written, so a batch on the old
    set never closes the ledger rows an install just reopened (the install's ``seed`` runs after it commits).
    A batch that read the old set within the few milliseconds between that check and its commit is reopened by
    the seed, which reopens every ``done`` row of another analyser."""
    held = await lock_photos(session, keys)
    located = {} if policy == 'drop' else await repo.positions(session, held)
    nearest = await repo.nearest_places(session, located)
    points = (
        await repo.nearest_points(session, located, max_m=poi.MAX_DISTANCE_M)
        if points_version is not None and policy == 'store'
        else {}
    )
    if await points_repo.loaded_version(session) != points_version:
        raise PointsChangedError
    no_town = {k: at for k, at in located.items() if (n := nearest.get(k)) is None or n.km > MAX_KM}
    countries = await repo.countries_at(session, no_town)
    rows = [
        row
        for k in held
        if (
            row := place_row(
                k, analyser_id, nearest.get(k), policy, countries.get(k), points.get(k)
            )
        )
        is not None
    ]
    placed = {r['photo_key'] for r in rows}
    await repo.write_places(session, project, rows)
    cleared = await repo.clear_places(session, [k for k in held if k not in placed])
    await record_ledger(
        session, project, [LedgerEntry(k, 'geocoder', analyser_id, 'done') for k in held]
    )
    return {'placed': len(placed), 'cleared': cleared}


async def versions(session: Any) -> tuple[str | None, int] | None:
    """The points version loaded now and the analyser of the combined data sets (``None``: no towns data set)."""
    version = await repo.dataset_version(session)
    if version is None:
        return None
    points_version = await points_repo.loaded_version(session)
    analyser_id = await geocoder_analyser(session, poi.analysed_version(version, points_version))
    return points_version, analyser_id


async def _job_versions(ctx: JobContext) -> tuple[str | None, int] | None:
    async with ctx.session() as session:
        return await versions(session)


async def run_places_job(ctx: JobContext) -> dict[str, Any]:
    """``library_places``: the open ``geocoder`` rows of the bound library, 1,000 per transaction in
    key order. With no data set loaded it ends at once and leaves the rows open. A batch that finds the
    points data set replaced under it is rolled back and run again with the new versions, at most
    :data:`MAX_RESTARTS` times in one run (then the run ends with ``reason: points_changing``, rows open)."""
    totals: dict[str, Any] = {'photos': 0, 'placed': 0, 'cleared': 0}
    after = 0
    restarts = 0
    async with bound_job_project(ctx) as project:
        current = await _job_versions(ctx)
        if current is None:
            return {**totals, 'reason': 'no_dataset'}
        points_version, analyser_id = current
        while not ctx.cancelled():
            try:
                async with ctx.session() as session:
                    keys = await repo.pending_photos(session, project, after=after, limit=BATCH)
                    if not keys:
                        break
                    await lock_photos(session, keys)
                    policy = await settings_repo.location_policy_for_write(session, project)
                    counts = await place_batch(
                        session,
                        project,
                        keys,
                        policy=policy,
                        analyser_id=analyser_id,
                        points_version=points_version,
                    )
            except PointsChangedError:
                restarts += 1
                renewed = await _job_versions(ctx)
                if restarts > MAX_RESTARTS or renewed is None:
                    return {**totals, 'reason': 'points_changing'}
                points_version, analyser_id = renewed
                continue
            after = keys[-1]
            totals['photos'] += len(keys)
            totals['placed'] += counts['placed']
            totals['cleared'] += counts['cleared']
            await ctx.progress(totals['photos'], None, 'places', totals)
    return totals
