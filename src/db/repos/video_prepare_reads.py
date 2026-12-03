"""The videos the app is about to show, for the prepare-ahead job (chapter 14, lane L-TP).

Every function takes a session inside ``project_tx``. A video in the locked folder or the trash is never listed
(``NOT s.locked``, ``s.trashed_at IS NULL``: chapter 13). Each row carries the stream facts the codec rules read,
the modes that have a row (ready, preparing or failed) and whether the storyboard exists, so the job decides in memory what is
missing and no statement runs per video. Statements and the index each uses (plan tests:
``tests/db/test_video_prepare_plans.py``):

* ``todays_pick``: the primary key of ``featured_log`` ``(project_id, featured_on, photo_key)``, then each photo by
  its primary key;
* ``best_highlights``: ``ix_video_highlights_score`` ``(project_id, score DESC, photo_key DESC)``, read from the best
  and stopped at the limit;
* the modes made, per video: ``uq_video_playables_video_mode`` ``(project_id, video_key, mode)`` by its first two columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.domain.video_codec import VideoFacts


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class Candidate:
    """A video to prepare for, with what is already made."""

    video_key: int
    image_id: uuid.UUID
    facts: VideoFacts
    made: frozenset[str]
    has_storyboard: bool


_COLUMNS = (
    'v.video_key, ph.image_id, v.container, v.codec, v.codec_string, v.audio_codec, v.bit_depth, v.transfer, '
    'v.width, v.height, v.rotation_deg, v.frame_rate, v.size_bytes, v.duration_s, '
    'v.storyboard IS NOT NULL AS has_storyboard, '
    '(SELECT COALESCE(array_agg(p.mode), CAST(ARRAY[] AS text[])) FROM video_playables p '
    'WHERE p.project_id = :project AND p.video_key = v.video_key) AS made '
)
_LIVE = 's.project_id = :project AND s.trashed_at IS NULL AND NOT s.locked'
TODAYS_PICK_SQL = text(
    f'SELECT {_COLUMNS}'  # nosec B608  constant fragments; values are bound
    'FROM featured_log f JOIN photo_state s ON s.photo_key = f.photo_key '
    'JOIN photos ph ON ph.photo_key = f.photo_key JOIN library_videos v ON v.photo_key = f.photo_key '
    f"WHERE f.project_id = :project AND f.featured_on = :day AND s.media_kind = 'video' AND {_LIVE} "
    'ORDER BY f.photo_key LIMIT :n'
)
BEST_HIGHLIGHTS_SQL = text(
    f'SELECT {_COLUMNS}'  # nosec B608  constant fragments; values are bound
    'FROM video_highlights h JOIN photo_state s ON s.photo_key = h.photo_key '
    'JOIN photos ph ON ph.photo_key = h.photo_key JOIN library_videos v ON v.photo_key = h.photo_key '
    f'WHERE h.project_id = :project AND {_LIVE} '
    'ORDER BY h.score DESC, h.photo_key DESC LIMIT :n'
)


def _candidate(row: object) -> Candidate:
    r = row._mapping  # type: ignore[attr-defined]
    return Candidate(
        r['video_key'],
        r['image_id'],
        VideoFacts(
            container=r['container'],
            codec=r['codec'],
            codec_string=r['codec_string'],
            audio_codec=r['audio_codec'],
            bit_depth=r['bit_depth'],
            transfer=r['transfer'],
            width=r['width'],
            height=r['height'],
            rotation_deg=r['rotation_deg'],
            frame_rate=r['frame_rate'],
            size_bytes=r['size_bytes'],
            duration_s=r['duration_s'],
        ),
        frozenset(r['made']),
        r['has_storyboard'],
    )


async def todays_pick(
    session: AsyncSession, project: uuid.UUID, day: dt.date, limit: int
) -> list[Candidate]:
    """The videos among the photos featured on ``day``, by photo key."""
    rows = await session.execute(TODAYS_PICK_SQL, {'project': project, 'day': day, 'n': limit})
    return [_candidate(r) for r in rows]


async def best_highlights(session: AsyncSession, project: uuid.UUID, limit: int) -> list[Candidate]:
    """The videos whose highlight scored best, best first."""
    rows = await session.execute(BEST_HIGHLIGHTS_SQL, {'project': project, 'n': limit})
    return [_candidate(r) for r in rows]
