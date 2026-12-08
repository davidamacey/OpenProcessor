"""What the saved-copy state of a video reads of the jobs table: the newest clip job asked for the video.

The statement runs inside ``project_tx`` and names its index (plan test ``tests/db/test_video_plans.py``):
``ix_jobs_project_recent`` (``project_id``, ``kind``, ``created_at DESC``), read from the newest row of the
project's clip jobs inside the window and stopped at the first of this video (its ``scope`` is the video's id).
The window bounds the walk: a job older than it is not the answer to "what became of my copy".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

WINDOW_S: Final = 24 * 60 * 60
"""How long a finished or failed clip job still answers the state of a video's copy."""


@dataclass(frozen=True)
class ClipJob:
    """The newest clip job of a video: its status and the source and span it was asked for."""

    status: str
    source: str | None
    start_s: float | None
    end_s: float | None


LATEST_SQL = text(
    "SELECT status, params ->> 'source' AS source, (params ->> 'start_s')::double precision AS start_s, "
    "(params ->> 'end_s')::double precision AS end_s FROM jobs "
    'WHERE project_id = :project AND kind = :kind AND created_at > now() - make_interval(secs => :window) '
    'AND scope = :scope ORDER BY created_at DESC LIMIT 1'
)


async def latest_job(
    session: AsyncSession, project: uuid.UUID, kind: str, scope: str
) -> ClipJob | None:
    """The newest job of ``kind`` for the video named by ``scope`` inside :data:`WINDOW_S`, or ``None``."""
    row = (
        await session.execute(
            LATEST_SQL, {'project': project, 'kind': kind, 'scope': scope, 'window': WINDOW_S}
        )
    ).first()
    return None if row is None else ClipJob(row.status, row.source, row.start_s, row.end_s)
