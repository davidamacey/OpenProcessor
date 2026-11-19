"""The ``source_backfill`` job: the bound project's capture data and location policy, on the record.

Two steps, chosen by ``params['steps']`` (default both, in this order): ``capture`` reads the capture
data of every photo that has none (its work list, in photo key order), then ``location_purge``
brings the stored positions within the project's location policy (a switch to a stricter policy
starts the job with that step alone, ``services/curation/location_policy``).

Pausable and sliced (``slice_s``): the handler returns :class:`Yield` at a page boundary once
its slice ran, and :class:`Paused` when a pause was requested; the cursor (the last photo key
done by each step) is checkpointed after each page, so a resumed delivery continues after it and
the counts carry over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.services.curation.location_policy_store import get_location_policy, read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.source_backfill.capture import (
    CaptureCounts,
    capture_analyser,
    capture_page,
    capture_writes,
    read_captures,
    store_captures,
)
from src.services.source_backfill.location_purge import purge_page, settle
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    import uuid

    from src.tasks.runtime.context import JobContext

STEP_CAPTURE: Final = 'capture'
STEP_LOCATION_PURGE: Final = 'location_purge'
STEPS: Final = (STEP_CAPTURE, STEP_LOCATION_PURGE)


class UnknownStepError(ValueError):
    """``params['steps']`` names a step this job does not have."""


def _steps(ctx: JobContext) -> tuple[str, ...]:
    asked = ctx.params.get('steps')
    if asked is None:
        return STEPS
    unknown = sorted(set(asked) - set(STEPS))
    if unknown:
        msg = f'unknown source_backfill steps: {unknown}'
        raise UnknownStepError(msg)
    return tuple(step for step in STEPS if step in asked)


@dataclass
class _State:
    """The walks' cursors and counts: what a checkpoint carries and a resumed delivery restores."""

    after: int = 0
    captured: CaptureCounts = field(default_factory=CaptureCounts)
    scanned: int = 0
    purge_after: int = 0
    purged: int = 0
    settled: bool = False
    walked: bool = False

    @classmethod
    def restore(cls, saved: dict[str, Any]) -> _State:
        return cls(
            after=int(saved.get('after', 0)),
            captured=CaptureCounts(**saved.get('capture', {})),
            scanned=int(saved.get('scanned', 0)),
            purge_after=int(saved.get('purge_after', 0)),
            purged=int(saved.get('purged', 0)),
            settled=bool(saved.get('settled', False)),
            walked=bool(saved.get('walked', False)),
        )

    def cursor(self) -> dict[str, Any]:
        return {
            'after': self.after,
            'capture': {k.removeprefix('capture_'): v for k, v in self.captured.as_dict().items()},
            'scanned': self.scanned,
            'purge_after': self.purge_after,
            'purged': self.purged,
            'settled': self.settled,
            'walked': self.walked,
        }

    def tally(self) -> dict[str, Any]:
        return {
            'scanned': self.scanned,
            **self.captured.as_dict(),
            'location_purged': self.purged,
        }


async def _interrupted(ctx: JobContext, state: _State) -> JobResult | Yield | Paused | None:
    if ctx.cancelled():
        return JobResult({'cancelled': True, **state.tally()})
    if ctx.paused():
        return Paused()
    if ctx.slice_due():
        return Yield()
    return None


async def _walk(
    ctx: JobContext, state: _State, project_id: uuid.UUID
) -> JobResult | Yield | Paused | None:
    """The capture walk; ``None`` once the work list is done. The front is asked between the
    page's read and its write, never inside a transaction."""
    policy = await get_location_policy()
    async with ctx.session() as session:
        reader = await capture_analyser(session)
    while True:
        if (stop := await _interrupted(ctx, state)) is not None:
            return stop
        async with ctx.session() as session:
            page = await capture_page(session, project_id, reader, state.after)
        if not page:
            state.walked = True
            await ctx.checkpoint(state.cursor())
            return None
        writes = capture_writes(policy, reader, page, await read_captures(page))
        async with ctx.session() as session:
            state.captured.add(await store_captures(session, project_id, writes))
        state.after = page[-1][0]
        state.scanned += len(page)
        await ctx.checkpoint(state.cursor())
        await ctx.progress(state.scanned, None, STEP_CAPTURE, state.tally())


async def _stored_policy() -> str:
    """The policy as stored now. This worker's own cache can still hold the previous one (an
    earlier job here read it within the TTL), and a purge run under it would change nothing."""
    return (await read_location_policy(fresh=True))[0]


async def _purge(
    ctx: JobContext, state: _State, project_id: uuid.UUID
) -> JobResult | Yield | Paused | None:
    """The location-purge walk; ``None`` once every photo of the project was seen."""
    policy = await _stored_policy()
    if policy == 'store':
        return None
    if not state.settled:
        await settle()
        state.settled = True
    while True:
        if (stop := await _interrupted(ctx, state)) is not None:
            return stop
        async with ctx.session() as session:
            done = await purge_page(session, project_id, await _stored_policy(), state.purge_after)
        if done.last_photo_key is None:
            return None
        state.purge_after = done.last_photo_key
        state.purged += done.updated
        await ctx.checkpoint(state.cursor())
        await ctx.progress(state.purged, None, STEP_LOCATION_PURGE, state.tally())


async def run(ctx: JobContext) -> JobResult | Yield | Paused:
    """``source_backfill``: capture data, then the location policy."""
    steps = _steps(ctx)
    state = _State.restore(dict(ctx.resume_from or {}))
    async with bound_job_project(ctx) as project_id:
        walking = STEP_CAPTURE in steps and not state.walked
        if walking and (stop := await _walk(ctx, state, project_id)) is not None:
            return stop
        if (
            STEP_LOCATION_PURGE in steps
            and (stop := await _purge(ctx, state, project_id)) is not None
        ):
            return stop
    return JobResult(state.tally(), with_errors=state.captured.unreadable > 0)
