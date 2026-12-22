"""The statements that finish an erasure its job left (``services/erasure/redrive.py``, and
``files.drop_held_again`` for a resumed job).

A row is *dead* when it is still ``running`` and its job can no longer move (terminal, or gone: the
reaper and a hard kill bypass the handler). A row has *work left* when it holds files to remove and no
job can still remove them. A row whose job is live, paused or interrupted (resumable) is neither.
``transcript:`` entries are the transcript sweep's (``video_transcripts.pending_rows``), not ours, and an
``unwalked:`` entry is a record with no file.

Every function takes the caller's deployment-wide session and never commits: a row of a project can name
a job of another one (a copy's erasure), which a project's own scope cannot see. The rows are found by
``ix_erasure_jobs_work_left`` or ``ix_erasure_jobs_job_id``, their jobs by ``pk_jobs``.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, LargeBinary, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.repos.erasure import JobRow
from src.domain import job_states as js


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class DeadRow:
    id: uuid.UUID
    subject_kind: str
    counts: Mapping[str, int]


@dataclass(frozen=True)
class WorkRow:
    """A row with files left, how far its erasure reached and who it acted as."""

    row: JobRow
    reach_copies: bool | None
    """``None``: from before the upgrade, with no job left to say."""
    actor_user_key: int | None


_JOB_ENDED = '(e.job_id IS NULL OR j.status = ANY(:terminal))'
_DEAD_ROWS: Final = text(
    f"""SELECT e.id, e.subject_kind, e.counts FROM erasure_jobs e LEFT JOIN jobs j ON j.id = e.job_id
WHERE e.project_id = :p AND e.state = 'running' AND {_JOB_ENDED}
ORDER BY e.id FOR UPDATE OF e SKIP LOCKED"""  # nosec B608  a constant of this module
).bindparams(bindparam('terminal', type_=ARRAY(Text())))
_RUNNING_ROWS_OF_JOB: Final = text(
    """SELECT id, subject_kind, counts FROM erasure_jobs
WHERE job_id = :job AND state = 'running' ORDER BY id FOR UPDATE"""
)
_SETTLE: Final = text(
    """UPDATE erasure_jobs SET state = 'failed', finished_at = now(), photo_keys = NULL, entity_key = NULL
WHERE id = ANY(:ids) AND state = 'running'"""
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))
_WORK_LEFT: Final = text(
    f"""SELECT e.id, e.project_id, e.state, e.counts, e.pending_files, e.reach_copies, e.actor_user_key
FROM erasure_jobs e LEFT JOIN jobs j ON j.id = e.job_id
WHERE e.project_id = :p AND cardinality(e.pending_files) > 0 AND e.state <> 'running'
  AND EXISTS (SELECT 1 FROM unnest(e.pending_files) AS f
              WHERE f NOT LIKE 'transcript:%' AND f NOT LIKE 'unwalked:%')
  AND {_JOB_ENDED}
ORDER BY e.created_at, e.id LIMIT :n"""  # nosec B608  a constant of this module
).bindparams(bindparam('terminal', type_=ARRAY(Text())))


# What a row's entries name that the project holds again. Each branch probes an index: uq_photos_image_id,
# ix_photos_storage_key, fk_index photo_files.project_id, uq_photos_sha256, ix_photo_files_sha256 and
# uq_storage_tree_links_link_path.
_HELD_AGAIN: Final = text(
    """SELECT 'image' AS kind, replace(image_id::text, '-', '') AS value FROM photos
  WHERE project_id = :p AND image_id = ANY(:images)
UNION ALL SELECT 'photo_key', storage_key FROM photos WHERE project_id = :p AND storage_key = ANY(:keys)
UNION ALL SELECT 'key', storage_key FROM photo_files WHERE project_id = :p AND storage_key = ANY(:keys)
UNION ALL SELECT 'photo_sha', encode(content_sha256, 'hex') FROM photos
  WHERE project_id = :p AND content_sha256 = ANY(:shas)
UNION ALL SELECT 'sha', encode(content_sha256, 'hex') FROM photo_files
  WHERE project_id = :p AND content_sha256 = ANY(:shas)
UNION ALL SELECT 'link', link_path FROM storage_tree_links WHERE project_id = :p AND link_path = ANY(:links)"""
).bindparams(
    bindparam('images', type_=ARRAY(UUID(as_uuid=True))),
    bindparam('keys', type_=ARRAY(Text())),
    bindparam('shas', type_=ARRAY(LargeBinary())),
    bindparam('links', type_=ARRAY(Text())),
)


async def held_again(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    images: Sequence[uuid.UUID],
    keys: Sequence[str],
    shas: Sequence[bytes],
    links: Sequence[str],
) -> set[tuple[str, str]]:
    """``(kind, value)`` of each image id (wire form), storage key, content hash (hex) and link path
    among those given that a row of the project holds now. A key or hash is ``key``/``sha`` when any
    row holds it, a photo's or a member file's, and also ``photo_key``/``photo_sha`` when a photo's
    does: what is made from a photo item (its exported sidecar, its RAW preview) is no member's."""
    params = {
        'p': project_id,
        'images': list(images),
        'keys': list(keys),
        'shas': list(shas),
        'links': list(links),
    }
    found = {(r.kind, r.value) for r in await session.execute(_HELD_AGAIN, params)}
    return found | {(kind.removeprefix('photo_'), value) for kind, value in found}


# The project's row FOR UPDATE: an insert into ``jobs`` takes FOR KEY SHARE on it through the foreign key,
# so none is added to the project before this transaction ends. Two statements: the second one's snapshot
# is taken after the lock (https://www.postgresql.org/docs/18/explicit-locking.html#LOCKING-ROWS).
_LOCK_PROJECT: Final = text('SELECT id FROM projects WHERE id = :p FOR UPDATE')
_LIVE_JOB: Final = text(
    """SELECT 1 FROM jobs WHERE project_id = :p AND kind = ANY(:kinds) AND status <> ALL(:terminal)
LIMIT 1"""
).bindparams(bindparam('kinds', type_=ARRAY(Text())), bindparam('terminal', type_=ARRAY(Text())))


async def lock_without_file_writers(
    session: AsyncSession, project_id: uuid.UUID, kinds: Sequence[str]
) -> bool:
    """Lock the project against new jobs to the end of the transaction and say whether no job of
    ``kinds`` is live in it. A live one is looked for before the lock is taken, so a wait that is
    already certain locks nothing. False too when the project's row cannot be locked."""
    params = {'p': project_id, 'kinds': list(kinds), 'terminal': sorted(js.TERMINAL)}
    if (await session.execute(_LIVE_JOB, params)).first() is not None:
        return False
    if (await session.execute(_LOCK_PROJECT, {'p': project_id})).first() is None:
        return False
    return (await session.execute(_LIVE_JOB, params)).first() is None


def _dead(rows: Any) -> list[DeadRow]:
    return [DeadRow(r.id, r.subject_kind, dict(r.counts or {})) for r in rows]


async def lock_dead_rows(session: AsyncSession, project_id: uuid.UUID) -> list[DeadRow]:
    """The project's ``running`` rows whose job has ended or is gone, locked."""
    params = {'p': project_id, 'terminal': sorted(js.TERMINAL)}
    return _dead(await session.execute(_DEAD_ROWS, params))


async def lock_running_rows_of_job(session: AsyncSession, job_id: uuid.UUID) -> list[DeadRow]:
    """The job's ``running`` rows in every project, locked: for the job's own failing run."""
    return _dead(await session.execute(_RUNNING_ROWS_OF_JOB, {'job': job_id}))


async def settle_rows(session: AsyncSession, row_ids: Sequence[uuid.UUID]) -> None:
    """Move the rows to ``failed``: the subject is forgotten, the pending files stay."""
    await session.execute(_SETTLE, {'ids': list(row_ids)})


async def rows_with_work_left(
    session: AsyncSession, project_id: uuid.UUID, limit: int
) -> list[WorkRow]:
    """The oldest rows of the project that hold files no job will remove any more."""
    params = {'p': project_id, 'terminal': sorted(js.TERMINAL), 'n': limit}
    return [
        WorkRow(
            JobRow(r.id, r.project_id, r.state, dict(r.counts or {}), tuple(r.pending_files or ())),
            r.reach_copies,
            r.actor_user_key,
        )
        for r in await session.execute(_WORK_LEFT, params)
    ]
