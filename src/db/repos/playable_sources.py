"""The source a prepared copy is made from: a video's own file, or a Live still's clip (D-F2-1).

Every function takes a session inside ``project_tx``. Statements and the index each uses (plan tests:
``tests/db/test_video_playables_plans.py``):

* ``JOB_SOURCE_SQL``: the photo by ``uq_photos_image_id``, its copy by ``uq_video_playables_photo_mode``, and the
  source by one of two arms: ``library_videos`` by ``uq_library_videos_photo``, or ``motion_clips`` by its primary key
  with the member's ``photo_files`` row by its primary key (the source state is read there, never copied);
* ``MOTION_SOURCE_SQL``: the still's first ``motion`` member by the primary key of ``photo_files``
  ``(photo_key, role, storage_key)``, with its facts from ``motion_clips`` by its primary key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.domain.video_codec import FACT_COLUMNS, VideoFacts, facts_of_row


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


def _columns(alias: str) -> str:
    return ', '.join(f'{alias}.{name}' for name in FACT_COLUMNS)


JOB_SOURCE_SQL = text(
    f'SELECT p.playable_key, ph.photo_key, ph.image_id, src.path, src.source_state, {_columns("src")} '  # nosec B608  fixed column names
    'FROM photos ph JOIN video_playables p ON p.photo_key = ph.photo_key '
    'CROSS JOIN LATERAL ('
    f'SELECT v.path, v.source_state, {_columns("v")} '
    'FROM library_videos v WHERE v.photo_key = ph.photo_key '
    'UNION ALL '
    f'SELECT mc.storage_key, pf.source_state, {_columns("mc")} '
    'FROM motion_clips mc JOIN photo_files pf ON pf.photo_key = mc.photo_key '
    "AND pf.role = 'motion' AND pf.storage_key = mc.storage_key "
    'WHERE mc.photo_key = ph.photo_key) src '
    'WHERE ph.project_id = :project AND ph.image_id = :image_id AND p.project_id = :project '
    'AND p.mode = :mode AND p.job_id = :job_id'
)

MOTION_SOURCE_SQL = text(
    f'SELECT pf.storage_key, pf.source_state, mc.photo_key AS clip_key, {_columns("mc")} '  # nosec B608  fixed column names
    'FROM photo_files pf LEFT JOIN motion_clips mc ON mc.photo_key = pf.photo_key '
    'AND mc.storage_key = pf.storage_key '
    "WHERE pf.photo_key = :photo_key AND pf.role = 'motion' "
    'ORDER BY pf.storage_key LIMIT 1'
)


@dataclass(frozen=True)
class MotionSource:
    """A still's clip: its member file, that file's state and the stream facts stored when it became a member.

    ``facts`` is ``None`` for a member with no ``motion_clips`` row (a member written before the facts were kept):
    the plan answers it as unreadable, never as playable."""

    storage_key: str
    source_state: str
    facts: VideoFacts | None


async def motion_source(session: AsyncSession, photo_key: int) -> MotionSource | None:
    """The still's clip, or ``None`` when it has no ``motion`` member."""
    row = (await session.execute(MOTION_SOURCE_SQL, {'photo_key': photo_key})).one_or_none()
    if row is None:
        return None
    facts = None if row.clip_key is None else facts_of_row(row._mapping)
    return MotionSource(row.storage_key, row.source_state, facts)


__all__ = ['JOB_SOURCE_SQL', 'MOTION_SOURCE_SQL', 'MotionSource', 'motion_source']
