"""The daily pick: which stored memories a library shows on its day, and why.

The build stores every memory the library can make and the clean-up removes the stale ones; this step then
chooses for the day, once, after both (``library_memories_build`` ends with it, before the featured photos).
The ready, not dismissed memories that have an eligible photo now and were not shown in the last
``surfacing.shown_days`` are walked in keyset pages; each that has a reason today
(:func:`~src.domain.memory_surfacing.reason_today`) is scored with the terms the build stored and the three
terms the day changes (:func:`~src.domain.memory_surfacing.day_terms`); the best are read for their photos,
and :func:`~src.domain.memory_scoring.pick_offers` keeps at most ``surfacing.max_new_per_day`` of them, one
per kind, none sharing more than ``surfacing.max_overlap`` of its photos with a memory the person saved or
saw lately, one shown lately or one already picked. Nothing reads a memory's members to score it.

The rows of ``memory_surfaced`` are written once per day: the pick runs under the advisory lock
``LIBRARY_TODAY_PICK`` (PostgreSQL 18, explicit locking, advisory locks), finds the day's rows if there are
any and writes nothing. The member photos of the picks are marked shown (``photo_exposure``), so the
rediscover memories leave them alone. A memory the clean-up keeps because it was shown lately is exactly
what this writes.
"""

from __future__ import annotations

import datetime as dt
import heapq
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_memory_writes as writes, memory_surfaced as repo, photo_exposure
from src.db.repos.entities import lock_entities
from src.db.repos.photo_locks import lock_photos
from src.db.session import async_session_factory, project_tx
from src.domain import memory_scoring as scoring
from src.domain.memory_surfacing import MemoryFacts, Reason, SurfaceRules, day_terms, reason_today
from src.services.jobs.bound import bound_job_project
from src.services.library import settings as library_settings
from src.services.library.memories import builder
from src.services.library.memories.candidate_types import anniversary_years
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.ranking import effective_weights


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from src.schemas.curation.memories_profile import MemoriesProfileBody
    from src.services.library.memories.eligibility import Eligibility
    from src.tasks.runtime.context import JobContext

REACH: Final = 8
"""The best ``REACH x max_new_per_day`` scored memories are read for their photos; the overlap rule may
refuse some of them."""


@dataclass(frozen=True)
class Scored:
    """A memory with a reason today and its score for the day."""

    entity_key: int
    kind: str
    score: float
    reason: Reason


def rules_of(profile: MemoriesProfileBody) -> SurfaceRules:
    """The numbers of the profile the day's rules read."""
    return SurfaceRules(
        anniversary_years=profile.lifecycle.anniversary_years,
        shown_days=profile.surfacing.shown_days,
        year_in_review_from=profile.surfacing.year_in_review_from,
        year_in_review_to=profile.surfacing.year_in_review_to,
    )


async def _score_page(
    session: Any,
    project: uuid.UUID,
    day: dt.date,
    page: list[repo.CandidateRow],
    ctx: _Walk,
) -> list[Scored]:
    last = await repo.last_surfaced(session, project, [r.entity_key for r in page])
    for kind in sorted({r.kind for r in page} - ctx.dismissed.keys()):
        ctx.dismissed[kind] = (await writes.kind_history(session, project, kind)).n_dismissed
    scored: list[Scored] = []
    for r in page:
        facts = MemoryFacts(
            entity_key=r.entity_key,
            kind=r.kind,
            period_start=r.period_start,
            period_end=r.period_end,
            stage=r.stage,
            state=r.state,
            terms=r.score_terms,
            last_surfaced=last.get(r.entity_key),
            years_ago=anniversary_years(r.period_end, day),
        )
        reason = reason_today(facts, day, ctx.rules)
        if reason is None:
            continue
        terms = day_terms(facts, day, ctx.dismissed[r.kind], ctx.rules)
        scored.append(Scored(r.entity_key, r.kind, scoring.weighed(terms, ctx.weights), reason))
    return scored


@dataclass
class _Walk:
    rules: SurfaceRules
    weights: scoring.Weights
    dismissed: dict[str, int]


async def _best(
    session: Any,
    project: uuid.UUID,
    day: dt.date,
    profile: MemoriesProfileBody,
    recent: set[int],
    e: Eligibility,
) -> list[Scored]:
    """The best ``REACH x max_new_per_day`` memories with a reason, best first, from a keyset walk of the
    catalogue that keeps only that many."""
    walk = _Walk(rules_of(profile), scoring.Weights(**profile.weights.model_dump()), {})
    keep = REACH * profile.surfacing.max_new_per_day
    best: list[Scored] = []
    after: tuple[dt.date, int] | None = None
    while True:
        page = await repo.candidate_page(
            session,
            project,
            excluded=sorted(recent),
            excluded_persons=e.excluded_persons,
            where=e.member_where,
            params=e.params,
            after=after,
        )
        found = await _score_page(session, project, day, page, walk)
        best = heapq.nsmallest(keep, [*best, *found], key=lambda s: (-s.score, s.entity_key))
        if len(page) < repo.CANDIDATE_PAGE:
            return best
        after = (page[-1].period_start, page[-1].entity_key)


async def pick_day(project: uuid.UUID, day: dt.date) -> int:
    """Choose and record the memories shown on ``day`` (the library's day); how many rows were written (0 when
    the day already has its picks, nothing has a reason, or the profile allows none).

    A day is picked once: a second run, or a second picker at the same time, finds the rows and writes
    nothing.
    """
    async with async_session_factory()() as session:
        e = await eligibility(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        await repo.lock_day(session, project)
        if await repo.picks_of_days(session, project, [day]):
            return 0
        stored = await builder.load_profile(session, project)
        profile = stored.model_copy(
            update={'weights': await effective_weights(session, project, stored)}
        )
        surfacing = profile.surfacing
        if surfacing.max_new_per_day == 0:
            return 0
        recent = await repo.recent_picks(
            session, project, day - dt.timedelta(days=surfacing.shown_days)
        )
        best = await _best(session, project, day, profile, recent, e)
        sets = await repo.photo_sets(session, project, [*(s.entity_key for s in best), *recent])
        seen_since = dt.datetime.combine(
            day - dt.timedelta(days=surfacing.shown_days), dt.time.min, tzinfo=dt.UTC
        )
        kept = [sets[k] for k in sorted(recent) if k in sets]
        kept += await writes.kept_photo_sets(session, project, seen_since)
        by_key = {str(s.entity_key): s for s in best}
        chosen = scoring.pick_offers(
            [
                scoring.Offer(
                    str(s.entity_key), s.kind, s.score, sets.get(s.entity_key, frozenset())
                )
                for s in best
            ],
            kept,
            limit=surfacing.max_new_per_day,
            max_overlap=surfacing.max_overlap,
        )
        held = set(await lock_entities(session, [int(o.key) for o in chosen]))
        picks = [
            repo.Pick(day, s.entity_key, slot, s.reason.kind, s.reason.years)
            for slot, s in enumerate(by_key[o.key] for o in chosen)
            if s.entity_key in held
        ]
        written = await repo.insert_picks(session, project, day, picks)
        if written:
            await _mark_shown(
                session, project, [sets.get(p.entity_key, frozenset()) for p in picks]
            )
        return written


async def _mark_shown(session: Any, project: uuid.UUID, member_sets: list[frozenset[int]]) -> None:
    photos = sorted(frozenset().union(*member_sets))
    held = await lock_photos(session, photos)
    now = dt.datetime.now(dt.UTC)
    for start in range(0, len(held), photo_exposure.MAX_BATCH):
        await photo_exposure.mark_shown(
            session, project, held[start : start + photo_exposure.MAX_BATCH], now
        )


async def pick_after_build(ctx: JobContext, result: Mapping[str, Any]) -> int | None:
    """Pick today's memories when the nightly (or asked-for) build ran to its end: not after a paused build,
    nor one that did nothing because the library's memories are off. The rows written, or ``None`` when the
    step did not run."""
    if ctx.cancelled() or result.get('skipped') or ctx.project_id is None:
        return None
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session:
            day = await library_settings.local_today(session, project)
        return await pick_day(project, day)
