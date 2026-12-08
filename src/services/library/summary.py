"""``GET {L}``: the library's counts, each equal to the list it opens.

``photos_total`` and ``photos_undated`` are the timeline's own totals (``sum_timeline_now``, shown
photos) while nothing narrows the default list, else the grouped counts of that list; ``favourites`` is :func:`count_favourites`, which the Favourites album's ``member_count``
calls too, so the two cannot differ. While an exclusion rule hides photos, the photo counts are the
grouped counts of the lists they open (``query.count``), never the summed tallies.
``places_data_set`` is the loaded GeoNames version (``None`` until ``places install`` has run).
``coverage`` counts only the open ledger rows: a ``skipped`` row
counts as done, as nothing is left to compute for it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.queries.library_filter.exclusions import rules_of
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_photo_reads as reads, library_places as places_repo
from src.db.repos.library_track_reads import track_total, video_total
from src.domain.library_filter import UNDATED, LibraryFilterSpec
from src.domain.library_visibility import has_view
from src.schemas.curation.library_organise import CoverageCount, LibrarySummary
from src.services.library import query, timeline
from src.services.library.exclusion_filters import view_filter_of


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope

#: Coverage key -> the ledger kind that counts it. A key is served only for a kind whose row every
#: photo of a library gets at ingest (``INTERFACE.md`` 3.4). The counts are of photos: a video's rows wait for
#: the video analysis, which ``GET {L}/queues`` reports as ``video_backlog``, so no video is pending here.
COVERAGE_KINDS: Final[dict[str, str]] = {'faces': 'face_detector', 'people': 'face_grouping'}


def _project(scope: FilterScope) -> uuid.UUID:
    if scope.project_id is None:
        msg = 'a library count needs a scope bound to a project'
        raise ValueError(msg)
    return scope.project_id


async def _grouped(session: AsyncSession, scope: FilterScope, spec: query.ListSpec) -> int:
    return (await query.count(session, scope, spec)).n


async def count_favourites(session: AsyncSession, scope: FilterScope) -> int:
    """The photos the Favourites album lists (the ``favourites`` list of the visibility rule); the
    grouped count of that list while an exclusion rule hides photos."""
    if has_view(rules_of(scope)):
        return await _grouped(
            session, scope, query.ListSpec(LibraryFilterSpec(visibility='favourites'))
        )
    return await reads.favourites_count(session, _project(scope))


async def count_places(session: AsyncSession, scope: FilterScope) -> int:
    """The places the library's photos are in, among the photos the exclusion rules keep in view;
    lane L-A6 may change this body so it equals its ``Places`` list."""
    view = view_filter_of(scope)
    if view.applies:
        return await reads.place_count_where(session, _project(scope), view.where, view.params)
    return await reads.place_count(session, _project(scope))


async def _shown(session: AsyncSession, scope: FilterScope) -> reads.ShownPhotoCounts:
    """The default list's total and undated count: the summed tallies, or the grouped count of the
    list and of its ``undated`` bucket while an exclusion rule hides photos or the library setting
    ``hide_low_quality`` leaves photos out of the Photos list, or a stack run collapses near-copies to
    one tile (the tallies hold every photo, so the sidebar would count more photos than the grid
    shows)."""
    narrowed = isinstance(scope, LibraryScope) and (
        scope.hide_low_quality or scope.stack_run_id is not None
    )
    if not has_view(rules_of(scope)) and not narrowed:
        return await reads.shown_photo_counts(session, _project(scope))
    plain = (
        timeline.defaulted(scope, LibraryFilterSpec())
        if isinstance(scope, LibraryScope)
        else LibraryFilterSpec()
    )
    every = query.ListSpec(plain)
    undated = query.ListSpec(plain, buckets=query.buckets_of([UNDATED]))
    return reads.ShownPhotoCounts(
        await _grouped(session, scope, every), await _grouped(session, scope, undated)
    )


async def _videos_and_tracks(session: AsyncSession, scope: FilterScope) -> tuple[int, int]:
    """The videos and tracks the video and track lists show: the two index-only counts, or while an
    exclusion rule leaves some out the counts of the two lists (capped)."""
    view = view_filter_of(scope)
    if not (view.applies or view.tracks):
        return await reads.count_videos_and_tracks(session, _project(scope))
    videos = await video_total(session, _project(scope), view.on('v.photo_key'), view.params)
    tracks = await track_total(session, _project(scope), None, None, view.tracks, view.params)
    return videos.n, tracks.n


async def library_summary(session: AsyncSession, scope: FilterScope) -> LibrarySummary:
    """The summary of the bound library (the session is inside its ``project_tx``)."""
    project = _project(scope)
    shown = await _shown(session, scope)
    videos_and_photos = await reads.stored_photo_total(session, project)
    photos_stored = max(videos_and_photos - await reads.video_row_total(session, project), 0)
    videos, tracks = await _videos_and_tracks(session, scope)
    open_rows = await reads.open_ledger_counts(session, project, sorted(COVERAGE_KINDS.values()))
    coverage: dict[str, CoverageCount] = {}
    for key, kind in COVERAGE_KINDS.items():
        pending = open_rows.get((kind, 'pending'), 0)
        failed = open_rows.get((kind, 'failed'), 0)
        coverage[key] = CoverageCount(
            done=max(photos_stored - pending - failed, 0), pending=pending, failed=failed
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
