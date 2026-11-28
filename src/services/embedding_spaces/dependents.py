"""Queue the artefacts that read the primary space only, after a flip (embeddings plan 5.5).

Clustering, near-duplicate scores and the library's meanings are computed from the primary space's
vectors, so a flip makes each stale for that target. The meanings build reads the frame space; its
stored matches would otherwise keep the old encoder's scores. A library whose model has nothing to
score with answers ``meanings_off`` to the start, which means there is nothing stale to rebuild. The flip is already committed when these start, so a start that
is refused because the same job is already active (409 ``job_busy``) is not an error: the active
job is the one that will pick the new primary up on its next resolve.

A frame flip also reseeds the near-duplicate ``default`` profile the owner never edited, before the
score job reads it: its image cut belongs to the encoder the library now answers with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.repos import embedding_spaces as spaces_repo
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.services.clustering.job import start_run as start_cluster_run
from src.services.jobs.service import start_job
from src.services.library.meanings.build import (
    JOB_KIND as MEANINGS_JOB_KIND,
    start_build as start_meanings_build,
)
from src.services.near_duplicates.profiles import reseed_unedited_default


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_CLUSTER_TARGET = {Target.ITEM: 'item', Target.BOX: 'region_box'}
_NEAR_DUP_LEVEL = {Target.ITEM: 'item', Target.FRAME: 'image'}


def is_job_busy(exc: RequestRejectedError) -> bool:
    """Whether the job service refused a start because the same job is already active."""
    return isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'


def is_meanings_off(exc: RequestRejectedError) -> bool:
    """Whether the meanings build refused because the library has no model to score with."""
    return isinstance(exc.detail, dict) and exc.detail.get('error') == 'meanings_off'


async def _reseed_near_dup_cut(
    session: AsyncSession, project_id: uuid.UUID, primary: spaces_repo.SpaceRow
) -> None:
    async with project_tx(session, project_id):
        version = await spaces_repo.get_model_version_by_id(session, primary.model_version_id)
    if version is not None:
        await reseed_unedited_default(session, project_id, version.model_key)


async def queue_dependents(
    session: AsyncSession,
    project_id: uuid.UUID,
    primary: spaces_repo.SpaceRow,
    *,
    requested_by: str,
) -> list[str]:
    """Job kinds queued for the new primary of ``primary.target``; empty when it has no dependents."""
    queued: list[str] = []
    cluster_target = _CLUSTER_TARGET.get(primary.target)
    if cluster_target is not None:
        try:
            await start_cluster_run(
                session,
                project_id,
                target=cluster_target,
                level='class',
                embedding_field=primary.vector_field,
                requested_by=requested_by,
            )
            queued.append('cluster_run')
        except RequestRejectedError as exc:
            if not is_job_busy(exc):
                raise
    level = _NEAR_DUP_LEVEL.get(primary.target)
    if primary.target is Target.FRAME:
        await _reseed_near_dup_cut(session, project_id, primary)
    if level is not None:
        try:
            await start_job(
                session,
                'near_dup_score',
                project_id,
                params={'level': level},
                requested_by=requested_by,
            )
            queued.append('near_dup_score')
        except RequestRejectedError as exc:
            if not is_job_busy(exc):
                raise
    if primary.target is Target.FRAME:
        try:
            await start_meanings_build(session, project_id, None)
            queued.append(MEANINGS_JOB_KIND)
        except RequestRejectedError as exc:
            if not (is_job_busy(exc) or is_meanings_off(exc)):
                raise
    return queued


__all__ = ['is_job_busy', 'queue_dependents']
