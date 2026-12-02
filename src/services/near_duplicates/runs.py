"""Write a grouping run and flip it current, in one transaction.

The flip is the only place a run becomes ``current``: the old current run is superseded, the
new one finished with its counters and the ``near_dup.run`` event written, all or nothing. Older runs beyond the retention are pruned.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.db.repos import near_dup as repo
from src.domain import near_dup as rules
from src.services.events.publish import apublish
from src.services.near_duplicates.holdout import absorb
from src.services.phone.marks_job import start_stack_marks


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.near_duplicates.plan import LevelPlan
    from src.services.near_duplicates.profiles import ActiveProfile

type SessionScope = Callable[[], AbstractAsyncContextManager[AsyncSession]]


@dataclass(frozen=True)
class Env:
    """Everything a run needs: how to open a scoped session, the project, the plan and the profile.

    A level reads the record (its space's vector table, ``plan.vector_table``). ``started_at`` is the
    moment the job began: the run row is written after the scoring, and a column default would stamp
    that later moment (the same transaction time as ``finished_at``).
    """

    scope: SessionScope
    project_id: uuid.UUID
    profile: ActiveProfile
    plan: LevelPlan
    job_id: uuid.UUID | None
    started_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.UTC))


@dataclass(frozen=True)
class RunSummary:
    run_id: uuid.UUID
    members_scored: int
    dedup_groups: int
    leak_groups: int
    grouped_members: int
    largest_group: int
    oversized_split: int
    holdout_absorbed: int = 0


def _counters(
    scored: int,
    dedup: list[repo.GroupToWrite],
    leak: list[repo.GroupToWrite],
    oversized: int,
) -> dict[str, int]:
    sizes = [len(g.members) for g in (*dedup, *leak)]
    return {
        'members_scored': scored,
        'dedup_groups': len(dedup),
        'leak_groups': len(leak),
        'grouped_members': sum(len(g.members) for g in dedup),
        'largest_group': max(sizes, default=0),
        'oversized_split': oversized,
    }


async def write_and_flip(
    env: Env,
    *,
    mode: str,
    parent_run_id: uuid.UUID | None,
    dedup: list[repo.GroupToWrite],
    leak: list[repo.GroupToWrite],
    scored: int,
    oversized: int,
) -> RunSummary:
    """Insert the run and its groups as ``building``, then flip it current (one transaction)."""
    counters = _counters(scored, dedup, leak, oversized)
    async with env.scope() as session:
        await repo.discard_building(session, env.project_id, env.plan.level)
        run_id = await repo.start_run(
            session,
            project_id=env.project_id,
            level=env.plan.level,
            mode=mode,
            job_id=env.job_id,
            started_at=env.started_at,
            parent_run_id=parent_run_id,
            profile=(env.profile.config_id, env.profile.revision),
            params=env.plan.params,
            space=env.plan.space_key,
            algorithm_version=rules.ALGORITHM_VERSION,
        )
        await repo.write_groups(session, run_id, 'dedup', dedup)
        await repo.write_groups(session, run_id, 'leak', leak)
        run = await repo.get_run(session, run_id)
        assert run is not None  # inserted above
        replaced = await repo.current_run(session, env.project_id, env.plan.level)
        await repo.flip_current(session, run, counters)
        await repo.prune_runs(session, env.project_id, env.plan.level, rules.KEPT_SUPERSEDED_RUNS)
        if env.plan.is_item:
            # After every run row: the absorb's item locks come last (lock order, absorb's doc).
            counters['holdout_absorbed'] = await absorb(
                session, project_id=env.project_id, run_id=run_id, leak=leak
            )
            if counters['holdout_absorbed']:
                await repo.finish_run(session, run_id, counters, status='current')
        await apublish(
            'near_dup.run',
            {'run_id': str(run_id), 'level': env.plan.level, 'mode': mode, **counters},
            project=env.project_id,
            session=session,
        )
    if not env.plan.is_item:
        # a phone shows a library's image-level stacks; no marking trigger sees a run turn current
        await start_stack_marks(env.project_id, run_id, None if replaced is None else replaced.id)
    return RunSummary(run_id=run_id, **counters)
