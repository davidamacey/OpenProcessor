"""The occasion rules of the knowledge graph: a holiday's key, the weight an event gives a holiday, and whether an
event is a person's birthday (``docs/design/photo_library/knowledge_graph_plan.md`` 7.7).

A holiday's key has no year, so the same holiday over the years is one entity. A birthday needs the person's
presence at the event; a celebration meaning never names whose birthday it is, so this module takes no meaning.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

from src.domain.birthday_rule import kept_day
from src.domain.fold_entity import entity_name_key


EVE_WEIGHT: Final = 0.5
"""The weight of an event that covers the day before or after a holiday but not the holiday itself."""
BIRTHDAY_REACH_DAYS: Final = 1
"""An event counts as a birthday when one of its days is this many days from the birthday or less."""


def holiday_key(country: str, subdivision: str | None, name: str) -> str:
    """``holiday:<country>[-<subdivision>]:<folded name>``, the same in every year."""
    place = country if subdivision is None else f'{country}-{subdivision}'
    return f'holiday:{place}:{entity_name_key(name)}'


def celebrates_weight(first: dt.date, last: dt.date, holiday_day: dt.date) -> float:
    """The weight of an event whose days run from ``first`` to ``last`` on a holiday: 1 when it covers the holiday,
    0.5 when it covers the day before or after, 0 otherwise."""
    if first <= holiday_day <= last:
        return 1.0
    eve = holiday_day - dt.timedelta(days=1)
    after = holiday_day + dt.timedelta(days=1)
    if first <= eve <= last or first <= after <= last:
        return EVE_WEIGHT
    return 0.0


def is_birthday(first: dt.date, last: dt.date, *, birth_month: int, birth_day: int) -> bool:
    """Whether an event from ``first`` to ``last`` has a day within :data:`BIRTHDAY_REACH_DAYS` of the birthday.

    The caller passes only persons who were present at the event; a 29 February birthday is kept on 28 February
    in a common year (:func:`~src.domain.birthday_rule.kept_day`).
    """
    reach = dt.timedelta(days=BIRTHDAY_REACH_DAYS)
    for year in range(first.year - 1, last.year + 2):
        birthday = dt.date(year, birth_month, kept_day(year, birth_month, birth_day))
        if first - reach <= birthday <= last + reach:
            return True
    return False
