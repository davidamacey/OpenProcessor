"""The library's memories jobs: thin registrations over ``services/library/memories``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.library.memories import featured, from_prompt, job, ranking, refresh, surfacing
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


async def build_then_feature(ctx: JobContext) -> dict[str, Any]:
    """The memories build; at its end (after the clean-up) today's memories are picked, a fit of the learned
    ranking is queued when the person's choices grew, then today's featured photos are queued."""
    result = await job.run_memories_job(ctx)
    surfaced = await surfacing.pick_after_build(ctx, result)
    if surfaced is not None:
        result['surfaced'] = surfaced
        result['ranking_fit_started'] = await job.fit_after_pick(ctx, result)
    await featured.start_after_build(ctx, result)
    return result


async def _text_tower() -> Any:
    return await from_prompt.open_text_tower()


register_job('library_memories_build', build_then_feature)
register_job('library_memory_refresh', refresh.run_refresh_job)
register_job('library_memory_ranking_fit', ranking.run_fit_job)
register_job('library_featured_build', featured.run_featured_job)
register_job(
    'library_memory_from_prompt',
    from_prompt.run_from_prompt_job,
    client_factories={'text_tower': _text_tower},
)
