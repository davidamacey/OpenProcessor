"""The export worker's card, held around an engine build.

``model_export`` and ``promote`` build a model's TensorRT engines in a child process of the export worker
(``export/export_tasks.py``, ``export/promote_tasks.py``), which no model eviction reaches. On a home footprint the job
claims the worker's card first, the way the other GPU jobs do (:mod:`src.tasks.runtime.gpu_claim`): the home sequencer
takes the served models off it and they come back on their next call.
"""

from __future__ import annotations

import contextlib
import functools
import socket
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.config.footprint import sequencer_enabled
from src.core.logging import get_logger
from src.db.repos import gpu_devices
from src.services.models import engine_build
from src.tasks.runtime.gpu_claim import claim_cards, release_cards


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from src.tasks.runtime.context import JobContext


logger = get_logger(__name__)


@contextlib.asynccontextmanager
async def card_held(ctx: JobContext) -> AsyncIterator[bool]:
    """Hold this worker's card. Yields True when the job was cancelled while it waited for the card, which was then
    never confirmed free. Without the home sequencer nothing is claimed: the Docker arbiter would stop every service
    it lists for a claim that names no card.

    Raises:
        GpuBusyError: the card stayed held past the wait (``gpu_busy``).
    """
    if not sequencer_enabled():
        yield False
        return
    try:
        await claim_cards(ctx, lambda session: gpu_devices.on_host(session, socket.gethostname()))
        yield ctx.cancelled()
    finally:
        try:
            await release_cards(ctx)
        except SQLAlchemyError as exc:
            logger.error('engine_build_card_release_failed', job_id=str(ctx.job_id), error=str(exc))


def engine_builder(
    ctx: JobContext,
    on_engine: Callable[[engine_build.EngineStarted], Awaitable[None]] | None = None,
) -> engine_build.EngineBuilder:
    """The product's engine builder for the job of ``ctx``, holding the card and stopped by the job's cancel;
    ``on_engine`` is told as each engine starts."""
    return functools.partial(
        engine_build.build_model_engines,
        cancelled=ctx.cancelled,
        card=functools.partial(card_held, ctx),
        on_engine=on_engine,
    )
