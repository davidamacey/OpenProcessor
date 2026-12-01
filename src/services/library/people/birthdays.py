"""The people whose birthday is a day: the card of the today screen, a created output.

A person an enabled person rule names at a level of ``CREATED_LEVELS`` (``block`` or ``hide``) is left out,
resolved to the end of the merge chain as :func:`~src.services.library.query.library_scope` resolves it, and so
is a person whose erasure runs. This is not the people list's clause (:func:`~src.services.library.people.listing.people_view`),
which removes only the people a ``hide`` rule names. Hidden and unnamed people are left out by the statement.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.queries.library_filter.exclusions import rules_of
from src.db.repos import person_faces
from src.db.repos.person_details import birthdays_on
from src.domain.fold_gallery_state import BirthDateRow
from src.domain.library_visibility import CREATED_LEVELS, PERSON_RULE
from src.domain.person_age import turns_on
from src.services.library.query import library_scope


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_FEBRUARY, _LEAP_DAY = 2, 29


@dataclass(frozen=True)
class BirthdayToday:
    """A person whose birthday is the day, and the age reached (``None`` without a birth year)."""

    person_id: uuid.UUID
    name: str
    turns: int | None


def _days_of(day: dt.date) -> list[int]:
    """The days of the month a birth date may hold for ``day``: 29 February folk are born on 28 February
    in a common year."""
    common_leap_day = (
        day.month == _FEBRUARY and day.day == _LEAP_DAY - 1 and not calendar.isleap(day.year)
    )
    return [day.day, _LEAP_DAY] if common_leap_day else [day.day]


async def left_out_people(session: AsyncSession, project: uuid.UUID) -> set[int]:
    """The people a created output leaves out: those a ``block`` or ``hide`` person rule names and those
    whose erasure runs (the session is inside ``project_tx``)."""
    scope = await library_scope(session, project, positions=False)
    left_out = {
        r.person_key
        for r in rules_of(scope)
        if r.subject_kind == PERSON_RULE and r.level in CREATED_LEVELS and r.person_key is not None
    }
    return left_out | await person_faces.persons_under_forget(session, project)


async def todays_birthdays(
    session: AsyncSession, project: uuid.UUID, day: dt.date
) -> list[BirthdayToday]:
    """The named, visible people whose birthday is ``day``, with the age they reach, in person-key order
    (the session is inside ``project_tx``)."""
    left_out = await left_out_people(session, project)
    found = await birthdays_on(session, project, day.month, _days_of(day), left_out)
    return [
        BirthdayToday(
            r.person_id,
            r.name,
            None if r.year is None else turns_on(BirthDateRow(day.month, day.day, r.year), day),
        )
        for r in found
    ]
