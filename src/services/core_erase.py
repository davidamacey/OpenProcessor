"""Erase one photo of ``core`` inside the request that asks (``DELETE /query/image/{image_id}``).

A request never waits for a queued job. The ``library_erasure`` job row the runner's rows point at
(``erasure_jobs.job_id``) is made and claimed in the request, the runner's single bounded chunk for
that one photo runs in-process under a time budget, and the row is finished ``completed`` or
``failed``: the audit row is the same one a queued erase leaves. If the budget ends first the row is
interrupted (a retry is spent), so the reaper hands it to a worker that resumes it from its
``erasure_jobs`` rows, and the request answers 504.
"""

from __future__ import annotations

import asyncio
import socket
from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.repos import jobs as jobs_repo
from src.db.session import project_tx
from src.domain import job_states as js
from src.services.erasure import runner
from src.services.jobs.service import insert_job


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

KIND = 'library_erasure'
#: The request's own time budget for one photo's chunk, in seconds.
ERASE_BUDGET_S = 20
LEASE_S = 2 * ERASE_BUDGET_S
_REQUESTER = 'core_api'


class ErasureNotAdmittedError(RuntimeError):
    """The job row could not be claimed (another erasure of ``core`` holds the group, or the row
    was taken)."""


async def _claim(session: AsyncSession, project_id: uuid.UUID, photo_key: int) -> jobs_repo.JobRow:
    owner = f'{_REQUESTER}@{socket.gethostname()}'
    async with project_tx(session, project_id):
        started = await session.run_sync(
            lambda sync: insert_job(
                sync,
                KIND,
                project_id,
                params={'subject': runner.PHOTO, 'photo_keys': [photo_key]},
                requested_by=_REQUESTER,
            )
        )
        claimed = await session.run_sync(
            lambda sync: jobs_repo.claim(sync, started.job.id, owner, LEASE_S)
        )
    if not isinstance(claimed, jobs_repo.Claimed):
        msg = f'the erasure job {started.job.id} could not be claimed ({claimed.reason})'
        raise ErasureNotAdmittedError(msg)
    return claimed.job


async def _close(
    session: AsyncSession,
    project_id: uuid.UUID,
    job: jobs_repo.JobRow,
    *,
    result: runner.ErasureResult | None,
    error: str | None,
) -> None:
    async with project_tx(session, project_id):
        if result is not None:
            await session.run_sync(
                lambda sync: jobs_repo.finish(
                    sync,
                    job.id,
                    job.fencing_token,
                    status=js.COMPLETED,
                    outcome=js.COMPLETED,
                    result=runner.job_result(result),
                )
            )
        else:
            await session.run_sync(
                lambda sync: jobs_repo.finish(
                    sync,
                    job.id,
                    job.fencing_token,
                    status=js.FAILED,
                    outcome='failed',
                    error_code='handler_error',
                    error_message=(error or '')[:500],
                )
            )


async def _interrupt(session: AsyncSession, project_id: uuid.UUID, job: jobs_repo.JobRow) -> None:
    async with project_tx(session, project_id):
        await session.run_sync(lambda sync: jobs_repo.interrupt(sync, job.id, job.fencing_token))


async def erase_photo(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> runner.ErasureResult:
    """Erase the photo with its items, faces, text, vectors and files; the row of the job that did
    it is finished. The session has no transaction in progress.

    Raises:
        RequestRejectedError: 409 ``job_busy`` (another erasure of the library is active), or 504
            when the budget ended and a worker will finish the erase.
    """
    job = await _claim(session, project_id, photo_key)
    try:
        async with asyncio.timeout(ERASE_BUDGET_S):
            result = await runner.erase_photos(
                job.id, project_id, runner.PhotoKeys((photo_key,)), reach_copies=True
            )
    except TimeoutError as exc:
        await _interrupt(session, project_id, job)
        raise RequestRejectedError(
            504,
            {
                'error': 'erasure_in_progress',
                'message': 'the erase did not finish in time; it continues in the background',
            },
        ) from exc
    except Exception as exc:
        await _close(session, project_id, job, result=None, error=str(exc))
        raise
    await _close(session, project_id, job, result=result, error=None)
    return result
