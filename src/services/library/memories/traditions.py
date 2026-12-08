"""The memory of a tradition: a calendar entry that repeats ("Family reunion", every August) becomes one memory
through the years, a chapter per year.

A series (``library_tradition_reads``: the occurrences that share a ``recurring_event_id``) makes a candidate
when enough of its ended occurrences hold at least :data:`~src.domain.calendar_albums.MIN_ALBUM_PHOTOS`
eligible photos in their album window (:func:`~src.domain.calendar_albums.album_window`, counted by the one
statement of :func:`~src.db.repos.calendar_albums.photo_counts`): in at least :data:`YEARLY_MIN_YEARS`
different years for a yearly series, or :data:`FREQUENT_MIN_OCCURRENCES` occurrences for a more frequent one.
Its pool is those windows (the newest :data:`USED_OCCURRENCES`), so the selection gives each year its share.

Not a tradition: a series of a disabled calendar (the read leaves it out), a series linked to a person (that is
the birthday memory), and a yearly all-day series typed ``birthday`` whose occurrences last one day (a birthday
waiting for its person; the ICS reader types every yearly all-day entry so). One whose occurrences last more
than one day (a yearly "Family reunion" of three days) is a tradition: no birthday lasts two days.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from typing import TYPE_CHECKING, Final

from src.db.repos import calendar_albums, library_tradition_reads as series_reads
from src.domain.calendar_albums import MIN_ALBUM_PHOTOS, album_window
from src.domain.calendar_words import PRIVATE_VISIBILITIES
from src.services.library.calendar.birthdays import BIRTHDAY
from src.services.library.memories.candidate_types import (
    BuildContext,
    Candidate,
    anniversary_years,
    span_facts,
)
from src.services.library.memories.kinds_more import calendar_title


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

YEARLY_MIN_YEARS: Final = 3
"""Different years a yearly series must have photos in."""
FREQUENT_MIN_OCCURRENCES: Final = 6
"""Occurrences with photos a series that repeats more than once a year must have."""
USED_OCCURRENCES: Final = 12
"""The newest occurrences with photos a tradition reads."""
LOOKED_AT: Final = 60
"""The newest ended occurrences of one series that are counted: a daily series is not read to its 2,000th."""
SERIES_PAGE: Final = 50
COUNT_CHUNK: Final = 50
"""Windows counted in one statement."""
COUNT_CAP: Final = 400
"""Photos counted in one window: the size of the tradition is a bounded sum."""
_PREFIX = 't'


def _days_long(occurrence: series_reads.Occurrence) -> int:
    """How many days an all-day occurrence lasts (its end date is exclusive); 1 for a timed one."""
    if occurrence.start_date is None:
        return 1
    stop = occurrence.end_date
    return max((stop - occurrence.start_date).days, 1) if stop is not None else 1


def _is_birthday_waiting(looked: Sequence[series_reads.Occurrence]) -> bool:
    """An unlinked series typed ``birthday`` whose occurrences all last one day."""
    return all(o.event_type == BIRTHDAY for o in looked) and all(_days_long(o) <= 1 for o in looked)


def is_frequent(looked: Sequence[series_reads.Occurrence]) -> bool:
    """Whether the series has two occurrences in one calendar year."""
    years = Counter(
        o.start_date.year if o.start_date else (o.start_at.year if o.start_at else 0)
        for o in looked
    )
    return any(n > 1 for n in years.values())


def enough(years: Sequence[int], *, frequent: bool) -> bool:
    """Whether ``years`` (one per occurrence that holds enough photos) make a tradition."""
    if frequent:
        return len(years) >= FREQUENT_MIN_OCCURRENCES
    return len(set(years)) >= YEARLY_MIN_YEARS


async def _counts(
    session: AsyncSession,
    ctx: BuildContext,
    windows: Sequence[tuple[dt.datetime, dt.datetime]],
) -> list[int]:
    """The eligible photos in each window (by the eligibility's conjuncts), stopped at :data:`COUNT_CAP`."""
    counts: list[int] = []
    for start in range(0, len(windows), COUNT_CHUNK):
        part = windows[start : start + COUNT_CHUNK]
        params = {**ctx.eligibility.params, f'{_PREFIX}project': ctx.project}
        wheres = []
        for i, (lo, hi) in enumerate(part):
            params[f'{_PREFIX}lo{i}'], params[f'{_PREFIX}hi{i}'] = lo, hi
            wheres.append(
                (
                    f's.project_id = :{_PREFIX}project',
                    f's.taken_local >= :{_PREFIX}lo{i}',
                    f's.taken_local < :{_PREFIX}hi{i}',
                    *ctx.eligibility.where,
                )
            )
        counts += await calendar_albums.photo_counts(
            session, wheres, [COUNT_CAP] * len(part), params
        )
    return counts


async def _candidate(
    session: AsyncSession, ctx: BuildContext, looked: list[series_reads.Occurrence]
) -> Candidate | None:
    if any(o.person_entity_key is not None for o in looked) or _is_birthday_waiting(looked):
        return None
    held = [(o, w) for o in looked if (w := album_window(o)) is not None]
    held.sort(key=lambda pair: pair[1][0], reverse=True)
    counts = await _counts(session, ctx, [w for _o, w in held])
    with_photos = [
        (o, w, n) for (o, w), n in zip(held, counts, strict=True) if n >= MIN_ALBUM_PHOTOS
    ]
    years = [w[0].year for _o, w, _n in with_photos]
    if not enough(years, frequent=is_frequent(looked)):
        return None
    used = with_photos[:USED_OCCURRENCES]
    windows = tuple(sorted(w for _o, w, _n in used))
    newest = used[0][0]
    first, last = windows[0][0].date(), (windows[-1][1] - dt.timedelta(microseconds=1)).date()
    private = any(o.visibility in PRIVATE_VISIBILITIES for o in looked)
    title = None if private else calendar_title(newest.summary, newest.visibility)
    source_key, series_id = newest.series
    return Candidate(
        'tradition',
        f'tradition:{source_key}:{series_id}',
        first,
        last,
        sum(n for _o, _w, n in used),
        span_facts(first, last)
        | {'years': sorted({w[0].year for w in windows})}
        | ({} if title is None else {'calendar_title': title}),
        ranges=windows,
        years_ago=anniversary_years(last, ctx.today),
    )


async def traditions(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """One candidate per repeating series that has photos through the years."""
    out: list[Candidate] = []
    after: series_reads.SeriesKey | None = None
    before = dt.datetime.combine(ctx.today, dt.time.min, tzinfo=dt.UTC)
    while True:
        page = await series_reads.series_page(session, ctx.project, after, SERIES_PAGE)
        found = await series_reads.occurrences(
            session,
            ctx.project,
            page,
            before_at=before,
            before_date=ctx.today,
            per_series=LOOKED_AT,
        )
        for key in page:
            looked = found.get(key, [])
            if len(looked) >= YEARLY_MIN_YEARS:
                made = await _candidate(session, ctx, looked)
                if made is not None:
                    out.append(made)
        if len(page) < SERIES_PAGE:
            return out
        after = page[-1]
