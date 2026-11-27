"""The facts of a month or a year memory: counts over the photos the person may see now.

Each number is a grouped count over the eligible photos of the memory's range (``library_memory_facts``),
taken when the memory is read and never stored, so a blocked person or a hidden photo is in none of them.
A fact with nothing to say is left out. Labels are served in the library's language from the title file
(``facts.<name>``); the total says it counts photos chosen for memories, which is fewer than the timeline's.
Only the kind ``period`` has facts; a month has the same facts as a year.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_facts as reads, settings as settings_repo
from src.domain.location_policy import DEFAULT_LOCATION_POLICY
from src.domain.memory_titles import load_templates
from src.schemas.curation.library_create import FactItem
from src.services.library import settings as library_settings
from src.services.library.memories.candidate_types import midnight


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.memories.eligibility import Eligibility

PERIOD = 'period'


def _item(
    labels: dict[str, str],
    name: str,
    value: str | int,
    *,
    count: int | None = None,
    ref: tuple[str, str] | None = None,
) -> FactItem:
    return FactItem(
        key=f'facts.{name}',
        label=labels[name],
        value=value,
        count=count,
        ref_kind=None if ref is None else ref[0],
        ref_id=None if ref is None else ref[1],
    )


async def period_facts(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    start: dt.date,
    end: dt.date,
    e: Eligibility,
) -> list[FactItem]:
    """The facts of a memory over its days ``start`` to ``end`` (inclusive); ``[]`` for a kind other than
    ``period``. Takes a session inside ``project_tx``."""
    if kind != PERIOD:
        return []
    lo, hi = midnight(start), midnight(end + dt.timedelta(days=1))
    row = await settings_repo.get_settings(session, project)
    policy = DEFAULT_LOCATION_POLICY if row is None else row.location_policy
    language = (
        library_settings.LibraryValues() if row is None else library_settings.values_of(row.library)
    ).language
    labels: dict[str, str] = load_templates(language)['facts']
    days = await reads.days_of_range(session, project, lo, hi, e.where, e.params)
    people = await reads.top_people(session, project, lo, hi, e.where, e.params)
    places: list[Any] = (
        []
        if policy == 'drop'
        else await reads.top_places(session, project, lo, hi, e.where, e.params)
    )
    trips = await reads.trips_in_range(session, project, lo, hi)
    out: list[FactItem] = []
    if days:
        out.append(_item(labels, 'photos', sum(d.n for d in days)))
        out.append(_item(labels, 'days', len(days)))
        busiest = max(days, key=lambda d: (d.n, -d.day.toordinal()))
        out.append(_item(labels, 'busiest_day', busiest.day.isoformat(), count=busiest.n))
    out += [
        _item(labels, 'people', p.name, count=p.n, ref=('person', str(p.entity_id))) for p in people
    ]
    out += [
        _item(labels, 'places', g.name or g.key, count=g.n, ref=('place', g.key)) for g in places
    ]
    if trips.count:
        out.append(_item(labels, 'trips', trips.count))
        if trips.title:
            out.append(_item(labels, 'longest_trip', trips.title))
    return out
