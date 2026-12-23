"""Stop the active job of an exclusive group before what it works on is removed.

A cancel is a database write (``service.cancel_job``) that the worker reads at its next heartbeat
(``OP_JOB_HEARTBEAT_TICK_S``, 15 s) and answers by stopping its work and putting back what it had placed. A
caller that deletes the job's files must therefore wait for the job to end: deleted earlier, they
are written again by the running job.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.repos import jobs as repo
from src.db.session import async_session_factory
from src.services.jobs import service


if TYPE_CHECKING:
    import uuid

STOP_TIMEOUT_S = 60.0
POLL_S = 1.0


async def stop_active_job(
    group: str, scope: str, project: uuid.UUID | None, *, requested_by: str
) -> bool:
    """Cancel the active job of ``group`` and ``scope`` and wait until it has ended; whether there was one.

    Raises:
        RequestRejectedError: 409 ``job_busy``: the job was told to stop and still runs after
            ``STOP_TIMEOUT_S`` (the caller removes nothing; asking again waits again).
    """
    deadline = asyncio.get_running_loop().time() + STOP_TIMEOUT_S
    asked: uuid.UUID | None = None
    while True:
        async with async_session_factory()() as session:
            async with service.transaction(session, project):
                active = await session.run_sync(
                    lambda sync: repo.active_job_id(sync, project, group, scope)
                )
            if active is None:
                return asked is not None
            if active != asked:
                asked = active
                try:
                    await service.cancel_job(session, active, project, requested_by=requested_by)
                except RequestRejectedError as exc:
                    if exc.detail.get('error') != 'job_finished':
                        raise
                continue
        if asyncio.get_running_loop().time() >= deadline:
            raise service.rejection(
                409,
                'job_busy',
                f'the {group} job of {scope} was told to stop and is still stopping; try again in a minute',
                active_job_id=str(active),
            )
        await asyncio.sleep(POLL_S)
