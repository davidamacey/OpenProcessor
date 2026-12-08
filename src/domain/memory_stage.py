"""The stage of a memory: ``draft`` while its period is still collecting photos, else ``ready``.

An event, a trip or a calendar memory whose last day was less than ``quiet_days`` before the library's day
waits as a draft, so a week-long trip is not made while its photos are still being imported. The stage keys on
when the photos were *taken* (the candidate's ``period_end``), never on when they arrived: a first import of
a twenty-year library makes no draft but the last week's events. Once ``ready_at`` is set (by the build
or by the person's "Finish now") the memory is ready for good.

Pure: no database, no clock.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    import datetime as dt

DRAFT: Final = 'draft'
READY: Final = 'ready'
COLLECTING_KINDS: Final = frozenset({'event', 'trip', 'calendar'})
"""The kinds whose period can still be growing."""


def stage_of(
    kind: str,
    period_end: dt.date,
    today: dt.date,
    quiet_days: int,
    ready_at: dt.datetime | None,
) -> str:
    """``draft`` or ``ready`` for a memory of ``kind`` whose period ended on ``period_end``; ``today`` is
    the library's day (:func:`src.domain.library_day.local_day`)."""
    if ready_at is not None or kind not in COLLECTING_KINDS:
        return READY
    return DRAFT if (today - period_end).days < quiet_days else READY
