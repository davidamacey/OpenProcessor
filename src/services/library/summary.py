"""``GET {L}``: the library's counts, each equal to the list it opens.

``photos_total`` and ``photos_undated`` are the timeline's own totals (``sum_timeline_now``, shown
photos); ``favourites`` is :func:`count_favourites`, which the Favourites album's ``member_count``
calls too, so the two cannot differ. ``places_data_set`` is the loaded GeoNames version (``None`` until ``places install`` has run).
``coverage`` counts only the open ledger rows: a ``skipped`` row
counts as done, as nothing is left to compute for it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import library_photo_reads as reads, library_places as places_repo
from src.schemas.curation.library_organise import CoverageCount, LibrarySummary


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope

#: Coverage key -> the ledger kind that counts it. A key is served only for a kind whose row every
#: photo of a library gets at ingest (``INTERFACE.md`` 3.4).
COVERAGE_KINDS: Final[dict[str, str]] = {'faces': 'face_detector', 'people': 'face_grouping'}


def _project(scope: FilterScope) -> uuid.UUID:
    if scope.project_id is None:
        msg = 'a library count needs a scope bound to a project'
        raise ValueError(msg)
    return scope.project_id


async def count_favourites(session: AsyncSession, scope: FilterScope) -> int:
    """The photos the Favourites album lists (the ``favourites`` list of the visibility rule)."""
    return await reads.favourites_count(session, _project(scope))


async def count_places(session: AsyncSession, scope: FilterScope) -> int:
    """The places the library's photos are in; lane L-A6 may change this body so it equals its
    ``Places`` list."""
    return await reads.place_count(session, _project(scope))


async def library_summary(session: AsyncSession, scope: FilterScope) -> LibrarySummary:
    """The summary of the bound library (the session is inside its ``project_tx``)."""
    project = _project(scope)
    shown = await reads.shown_photo_counts(session, project)
    stored = await reads.stored_photo_total(session, project)
    videos, tracks = await reads.count_videos_and_tracks(session, project)
    open_rows = await reads.open_ledger_counts(session, project, sorted(COVERAGE_KINDS.values()))
    coverage: dict[str, CoverageCount] = {}
    for key, kind in COVERAGE_KINDS.items():
        pending = open_rows.get((kind, 'pending'), 0)
        failed = open_rows.get((kind, 'failed'), 0)
        coverage[key] = CoverageCount(
            done=max(stored - pending - failed, 0), pending=pending, failed=failed
        )
    return LibrarySummary(
        photos_total=shown.total,
        videos_total=videos,
        tracks_total=tracks,
        photos_undated=shown.undated,
        coverage=coverage,
        favourites=await count_favourites(session, scope),
        albums=await reads.album_count(session, project),
        places_total=await count_places(session, scope),
        places_data_set=await places_repo.dataset_version(session),
    )
