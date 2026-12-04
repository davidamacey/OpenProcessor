"""The season a span of days falls in, for the words a title is written from."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.query_sentence_dates import SEASON_MONTHS


if TYPE_CHECKING:
    import datetime as dt


def _in(months: tuple[int, int], month: int) -> bool:
    first, last = months
    return first <= month <= last if first <= last else month >= first or month <= last


def season_of(start: dt.date, end: dt.date, *, southern: bool) -> str | None:
    """``summer``, ``autumn``, ``winter`` or ``spring`` when every month of ``start`` to ``end`` lies in one
    season of the hemisphere (the table the search sentence reads), else ``None``."""
    table = SEASON_MONTHS['south' if southern else 'north']
    months = {
        (start.year * 12 + start.month - 1 + i) % 12 + 1
        for i in range((end.year * 12 + end.month) - (start.year * 12 + start.month) + 1)
    }
    found = {name for name, span in table.items() for m in months if _in(span, m)}
    whole = [name for name, span in table.items() if all(_in(span, m) for m in months)]
    return whole[0] if len(found) == 1 and whole else None
