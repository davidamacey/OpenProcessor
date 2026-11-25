"""The library's memories jobs: thin registrations over ``services/library/memories``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.library.memories import featured, job
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


async def build_then_feature(ctx: JobContext) -> dict[str, Any]:
    """The memories build; at its end, today's featured photos are queued."""
    result = await job.run_memories_job(ctx)
    await featured.start_after_build(ctx, result)
    return result


register_job('library_memories_build', build_then_feature)
register_job('library_featured_build', featured.run_featured_job)
