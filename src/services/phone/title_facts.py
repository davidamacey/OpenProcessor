"""The facts of a page of memories a phone writes title drafts from (chapter 17 INTERFACE section 7).

Words only: a period, a length, the towns, regions and countries of the memory's photos, the people the person
named, a season and the words of the event meanings the memory matches. They are the inputs the memory's template
title is filled from (``src/services/library/memories/builder.py``: place, people, event kind), read for stored
memories by one set statement per kind for the whole page, never one per memory, over the photos the person may see
now. The place words follow the library's location policy: ``drop`` serves none, ``store_coarse`` no town.
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

from src.db.repos import (
    library_memory_title_facts as reads,
    library_place_reads as place_reads,
    meaning_reads,
    settings as settings_repo,
)
from src.domain.country_hemisphere import SOUTHERN_COUNTRIES
from src.domain.country_names import country_name
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_places, serves_towns
from src.domain.seasons import season_of
from src.schemas.curation.phone_titles import MAX_FACT_WORDS, TitleFacts
from src.services.library import settings as library_settings
from src.services.library.meanings import document


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.phone_hints import WantingMemory
    from src.services.library.memories.eligibility import Eligibility


def period_words(start: dt.date, end: dt.date) -> str:
    """The period as served words: ``June 2026``, ``June to August 2026`` or ``June 2025 to January 2026``."""
    first, last = calendar.month_name[start.month], calendar.month_name[end.month]
    if (start.year, start.month) == (end.year, end.month):
        return f'{first} {start.year}'
    if start.year == end.year:
        return f'{first} to {last} {start.year}'
    return f'{first} {start.year} to {last} {end.year}'


def place_words(
    places: Sequence[reads.PlaceOfMemory], regions: Mapping[tuple[str, str], str]
) -> list[str]:
    """One word per place, best first: the town, else its region (named by ``regions``), else its country."""
    words: list[str] = []
    for p in places:
        word = p.locality or regions.get((p.country_code or '', p.admin1 or ''))
        if word is None and p.country_code:
            word = country_name(p.country_code)
        if word and word not in words:
            words.append(word)
    return words[:MAX_FACT_WORDS]


def facts_of(
    memory: WantingMemory,
    *,
    places: Sequence[str],
    people: Sequence[str],
    events: Sequence[str],
    southern: bool,
) -> TitleFacts:
    """The facts of one memory from the words read for it."""
    return TitleFacts.model_validate(
        {
            'kind': memory.kind,
            'period': period_words(memory.period_start, memory.period_end),
            'days': (memory.period_end - memory.period_start).days + 1,
            'places': list(places),
            'people': list(people),
            'season': season_of(memory.period_start, memory.period_end, southern=southern),
            'events': list(events),
        }
    )


async def _language(session: AsyncSession, project: uuid.UUID) -> str:
    return (await library_settings.read_values(session, project)).language


async def _meaning_set() -> document.LoadedSet | None:
    return await document.load_set()


async def read(
    session: AsyncSession,
    project: uuid.UUID,
    memories: Sequence[WantingMemory],
    e: Eligibility,
) -> dict[int, TitleFacts]:
    """The facts of each memory of the page, by its entity key. The session is inside ``project_tx``."""
    keys = [m.entity_key for m in memories]
    row = await settings_repo.get_settings(session, project)
    policy = DEFAULT_LOCATION_POLICY if row is None else row.location_policy
    places = (
        await reads.places_of(session, project, keys, e.where, e.params)
        if serves_places(policy)
        else []
    )
    if not serves_towns(policy):  # a town stored before the purge is not told
        places = [replace(p, locality=None) for p in places]
    people = await reads.people_of(session, project, keys, e.where, e.params)
    event_keys = [m.event_key for m in memories if m.event_key is not None]
    meanings = await meaning_reads.meanings_of_events(session, event_keys)
    regions = await _regions(session, places)
    language = await _language(session, project)
    loaded = await _meaning_set() if event_keys else None

    places_by: dict[int, list[reads.PlaceOfMemory]] = defaultdict(list)
    for p in places:
        places_by[p.memory_key].append(p)
    people_by: dict[int, list[str]] = defaultdict(list)
    for person in people:
        people_by[person.memory_key].append(person.name)
    out: dict[int, TitleFacts] = {}
    for m in memories:
        mine = places_by[m.entity_key]
        events = [
            document.label_of(None if loaded is None else loaded.entry(r.name), r.name, language)
            for r in meanings.get(m.event_key or 0, [])
            if r.meaning_kind == 'event_kind'
        ][:MAX_FACT_WORDS]
        out[m.entity_key] = facts_of(
            m,
            places=place_words(mine, regions),
            people=people_by[m.entity_key][:MAX_FACT_WORDS],
            events=events,
            southern=bool(mine) and (mine[0].country_code or '') in SOUTHERN_COUNTRIES,
        )
    return out


async def _regions(
    session: AsyncSession, places: Sequence[reads.PlaceOfMemory]
) -> dict[tuple[str, str], str]:
    """The names of the regions of the places that have no town (one read for the page); none when every
    place has a town."""
    pairs = sorted(
        {
            (p.country_code, p.admin1)
            for p in places
            if not p.locality and p.country_code and p.admin1
        }
    )
    return await place_reads.admin1_names(session, pairs) if pairs else {}
