"""The library home's counts and one photo's detail, each read one statement by key or by summary.

Summary counts read ``sum_timeline_now`` and ``sum_photos_now`` (never a scan of ``photo_state``), the
favourites partial index, the video and track recency indexes, ``ix_entity_state_list``,
``ix_photo_places_filter`` and ``ix_analysis_ledger_open`` (open rows only). The detail statements each load
by the photo's key. Every function runs inside the caller's ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.queries.library_filter.visibility import visibility_clause
from src.domain.library_visibility import SHOWN
from src.domain.tallies import UNDATED_BUCKET


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ShownPhotoCounts:
    """Photos of the default list: all, and the ones with no date (``sum_timeline_now``)."""

    total: int
    undated: int


async def shown_photo_counts(session: AsyncSession, project_id: uuid.UUID) -> ShownPhotoCounts:
    """The default list's total and undated count: the sums the timeline's own totals are."""
    row = (
        await session.execute(
            text(
                'SELECT COALESCE(sum(n), 0)::bigint AS total, '
                'COALESCE(sum(n) FILTER (WHERE bucket = :undated), 0)::bigint AS undated '
                'FROM sum_timeline_now WHERE project_id = :project AND vis = :shown'
            ),
            {'project': project_id, 'undated': UNDATED_BUCKET, 'shown': SHOWN},
        )
    ).one()
    return ShownPhotoCounts(int(row.total), int(row.undated))


async def stored_photo_total(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Every stored photo of the project, trashed and hidden included (``sum_photos_now``)."""
    result = await session.execute(
        text('SELECT COALESCE(sum(n), 0)::bigint FROM sum_photos_now WHERE project_id = :project'),
        {'project': project_id},
    )
    return int(result.scalar_one())


async def count_videos_and_tracks(session: AsyncSession, project_id: uuid.UUID) -> tuple[int, int]:
    """``(videos, tracks)`` of the project, one statement of two index-only counts."""
    row = (
        await session.execute(
            text(
                'SELECT (SELECT count(*) FROM library_videos WHERE project_id = :project)::bigint, '
                '(SELECT count(*) FROM media_tracks WHERE project_id = :project)::bigint'
            ),
            {'project': project_id},
        )
    ).one()
    return int(row[0]), int(row[1])


async def favourites_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The photos the Favourites list holds, exact, over ``ix_photo_state_favourite``."""
    sql = f'SELECT count(*) FROM photo_state s WHERE s.project_id = :project AND {visibility_clause("favourites")}'  # nosec B608  constant fragment; value is bound
    return int((await session.execute(text(sql), {'project': project_id})).scalar_one())


async def album_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The person's live albums that are not merged into another (``ix_entity_state_list``)."""
    result = await session.execute(
        text(
            "SELECT count(*) FROM entity_state WHERE project_id = :project AND kind = 'album' "
            "AND merged_into IS NULL AND state = 'active'"
        ),
        {'project': project_id},
    )
    return int(result.scalar_one())


async def place_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The distinct places of the project's photos (``ix_photo_places_filter``)."""
    result = await session.execute(
        text(
            'SELECT count(DISTINCT geonames_id) FROM photo_places '
            'WHERE project_id = :project AND geonames_id IS NOT NULL'
        ),
        {'project': project_id},
    )
    return int(result.scalar_one())


async def open_ledger_counts(
    session: AsyncSession, project_id: uuid.UUID, kinds: Sequence[str]
) -> Mapping[tuple[str, str], int]:
    """``(kind, state) -> rows`` of the pending and failed ledger rows of ``kinds``: one grouped read
    of ``ix_analysis_ledger_open``, which holds only the rows that are not done."""
    rows = await session.execute(
        text(
            'SELECT kind, state, count(*)::bigint AS n FROM analysis_ledger '
            "WHERE project_id = :project AND kind = ANY(:kinds) AND state IN ('pending', 'failed') "
            'GROUP BY kind, state'
        ),
        {'project': project_id, 'kinds': list(kinds)},
    )
    return {(r.kind, r.state): int(r.n) for r in rows}
