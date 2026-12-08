"""The memory of photos the library has forgotten: once a week, good photos at least ``min_age_years`` old that
the product has not shown and the person has not opened for ``unseen_days``.

The pool is read by the one statement of ``photo_exposure.unseen_candidates`` (the newest ``per_year`` photos of
each year that pass the eligibility conjuncts, so an excluded person's photo and a utility photo are never in
it), and goes through the same shots and selection as every memory, so the chosen ones are the best and unlike
each other. A week is one subject (``rediscover:<ISO year>-W<week>``): a second build in the same week finds the
stored memory and rebuilds it instead of making another.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.db.repos import library_memory_reads as reads, photo_exposure
from src.services.library.memories.candidate_types import (
    BuildContext,
    Candidate,
    midnight,
    span_facts,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


def week_subject(day: dt.date) -> str:
    """The subject of the memory of the ISO week of ``day``."""
    year, week, _weekday = day.isocalendar()
    return f'rediscover:{year}-W{week:02d}'


def years_before(day: dt.date, years: int) -> dt.date:
    """``day`` ``years`` years earlier (29 February becomes the 28th in a common year)."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


async def rediscover(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """This week's candidate, or none when fewer than ``min_photos`` photos qualify."""
    cfg = ctx.profile.rediscover
    bounds = await reads.taken_bounds(session, ctx.project)
    before = midnight(years_before(ctx.today, cfg.min_age_years))
    if bounds is None or bounds[0] >= before:
        return []
    cutoff = dt.datetime.combine(ctx.today, dt.time.min, tzinfo=dt.UTC) - dt.timedelta(
        days=cfg.unseen_days
    )
    keys = await photo_exposure.unseen_candidates(
        session,
        ctx.project,
        before,
        cutoff,
        ctx.eligibility.where,
        ctx.eligibility.params,
        cfg.per_year,
        before.year - bounds[0].year + 1,
    )
    if len(keys) < cfg.min_photos:
        return []
    taken = [f.taken_local for f in await reads.photo_facts(session, ctx.project, keys)]
    if not taken:
        return []
    first, last = min(taken).date(), max(taken).date()
    facts = span_facts(first, last) | {'first_year': first.year}
    if last.year != first.year:
        facts['last_year'] = last.year
    return [
        Candidate(
            'rediscover',
            week_subject(ctx.today),
            first,
            last,
            len(keys),
            facts,
            photo_keys=tuple(keys),
        )
    ]
