"""The API refuses to start unless every required service answers and the schema is current.

Run once from the lifespan, before any other startup step. The probes of services that are
not the database live here because they use their clients; the waiting and the schema check
are shared with the workers (``src.db.schema_check``).

The frame engine is not a dependency of the start: it opens its port only after its models
load (minutes), and the routes that need it answer 503 ``engine_unavailable`` until then.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from src.clients import task_queue
from src.db.schema_check import (
    Clock,
    ProbeFailedError,
    check_control_plane,
    database_probe,
    wait_for_dependencies,
)


if TYPE_CHECKING:
    from collections.abc import Callable


def _queue_probe() -> None:
    """The task queue answers. ``ping()`` reports a dead broker as False and never raises."""
    if not task_queue.ping():
        raise ProbeFailedError('broker did not answer')


def startup_probes() -> dict[str, Callable[[], None]]:
    return {
        'database': database_probe,
        'queue': _queue_probe,
    }


async def require_control_plane(clock: Clock | None = None) -> None:
    """Wait for the dependencies, then check the schema head. Raises to refuse the start."""
    await asyncio.to_thread(wait_for_dependencies, startup_probes(), clock=clock)
    await asyncio.to_thread(check_control_plane)
