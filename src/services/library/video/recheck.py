"""Analysed videos the analysis would refuse today, put back to wait so it refuses them in plain words.

A refusal that the registered facts decide (``domain.video_analysis.refusal_from_facts``) is new in a release; a
video analysed before it (a clip of no duration "analysed" in zero windows) still reads done. The nightly health
check puts each such video's ledger row back to ``pending``; the dispatcher queues it, the analysis job's own
check refuses it, and the video says why. One pass reads the library by key, a page at a time, and stops at the
check's time limit; the next night goes on from the start, and a video refused meanwhile is ``failed``, so it is
never found again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, record_ledger
from src.db.repos.video_dispatch_reads import refusable_done
from src.services.library.video.register import ANALYSER_KIND, video_analyser


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

PAGE: Final = 200


async def requeue_refusable(
    ctx: JobContext, project: uuid.UUID, *, should_stop: Callable[[], bool]
) -> int:
    """Set ``pending`` the ledger row of every analysed video the analysis would refuse by its facts; the number
    put back. ``should_stop``: the run's time limit or a cancel."""
    after = 0
    total = 0
    while not should_stop():
        async with ctx.session() as session:
            keys = await refusable_done(session, project, after, PAGE)
        if not keys:
            break
        async with ctx.session() as session:
            analyser = await video_analyser(session)
            await record_ledger(
                session, project, [LedgerEntry(k, ANALYSER_KIND, analyser, 'pending') for k in keys]
            )
        total += len(keys)
        after = keys[-1]
    if total:
        logger.info('video_refusable_requeued', project=str(project), videos=total)
    return total
