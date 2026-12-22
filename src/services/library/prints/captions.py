"""The words that go with the photos of a print (``INTERFACE.md`` section 10).

A memory's title page holds its title, subtitle and period, and a chapter page its stored caption; an
album's is its name and the period of its photos; a range's is the period in words; a selection's is
"Selected photos" and the period. The title page's places are the towns with most photos of the period
(``top_places``, one statement); a photo's caption is the town it was taken in, read for the whole set by
one statement (``photo_towns``), and its day in words. Nothing is read per photo. Under the location
policy ``drop`` no place is served at all.

The functions open their own transactions (``eligibility`` must not run inside ``project_tx``): call
them with a session that is not inside one. English only (``date_words``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import (
    library_memory_facts,
    library_memory_views as views,
    library_place_reads,
    settings as settings_repo,
)
from src.db.session import project_tx
from src.domain import print_words
from src.domain.date_words import day_words
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_towns
from src.domain.wire_ids import parse_dashed
from src.services.library import albums
from src.services.library.memories.candidate_types import midnight
from src.services.library.memories.detail import not_found
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.shown_titles import shown_titles


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_prints import PrintSource
    from src.services.library.prints.picks import PrintPick


@dataclass(frozen=True)
class PhotoWords:
    """The caption of one photo: its town (``None`` without one, or where the location policy serves no
    town) and its day in words."""

    place: str | None
    day: str


@dataclass(frozen=True)
class PrintWords:
    """Every text a print draws from its source."""

    title: str
    subtitle: str | None
    period: str
    places: tuple[str, ...]
    chapter_captions: Mapping[int, str]
    """The caption of each chapter of a memory that has one, by chapter index."""
    photos: Mapping[int, PhotoWords]
    """By photo key."""


@dataclass(frozen=True)
class _Head:
    title: str
    subtitle: str | None
    start: dt.date | None
    end: dt.date | None
    chapter_captions: Mapping[int, str]
    withheld: str | None = None
    """The source's stored title where ``title`` may not be it: a print that holds it does not keep it."""


def _span(picks: Sequence[PrintPick]) -> tuple[dt.date, dt.date] | tuple[None, None]:
    if not picks:
        return None, None
    days = [p.taken.date() for p in picks]
    return min(days), max(days)


async def _head(
    session: AsyncSession,
    project: uuid.UUID,
    source: PrintSource,
    picks: Sequence[PrintPick],
    excluded: Collection[int],
) -> _Head:
    """The source's own title, subtitle, period and chapter captions (the session is inside ``project_tx``)."""
    first, last = _span(picks)
    if source.memory_id is not None:
        wanted = parse_dashed(source.memory_id)
        if wanted is None:
            raise not_found(source.memory_id)
        memory = await views.memory_row(session, project, wanted, excluded)
        if memory is None:
            raise not_found(source.memory_id)
        stored = await views.chapters(session, memory.entity_key)
        title = (await shown_titles(session, project)).title(memory)
        return _Head(
            title,
            memory.description or memory.subtitle,
            memory.period_start,
            memory.period_end,
            {c.idx: c.caption for c in stored if c.caption},
            None if title == memory.name else memory.name,
        )
    if source.range is not None:
        start, end = (
            dt.date.fromisoformat(source.range.start),
            dt.date.fromisoformat(source.range.end),
        )
        return _Head(print_words.period_words(start, end), None, start, end, {})
    if source.album_id is not None:
        if albums.is_favourites(project, source.album_id):
            return _Head(albums.FAVOURITES_TITLE, None, first, last, {})
        album = await albums.album_row(session, project, source.album_id)
        return _Head(album.name or '', album.description, first, last, {})
    return _Head(print_words.SELECTED_PHOTOS_TITLE, None, first, last, {})


async def words_for(
    session: AsyncSession,
    project: uuid.UUID,
    source: PrintSource,
    picks: Sequence[PrintPick],
    *,
    title: str | None = None,
) -> PrintWords:
    """The words of a print of ``source`` that holds ``picks``; ``title`` (the person's own, or the one the
    document holds) replaces the source's title, unless it is a source title that may no longer be shown."""
    e = await eligibility(session, project)
    async with project_tx(session, project):
        head = await _head(session, project, source, picks, e.excluded_persons)
        row = await settings_repo.get_settings(session, project)
        policy = DEFAULT_LOCATION_POLICY if row is None else row.location_policy
        places: tuple[str, ...] = ()
        towns: dict[int, str] = {}
        if serves_towns(policy):
            if head.start is not None and head.end is not None:
                found = await library_memory_facts.top_places(
                    session,
                    project,
                    midnight(head.start),
                    midnight(head.end + dt.timedelta(days=1)),
                    e.where,
                    e.params,
                )
                places = tuple(g.name for g in found if g.name)
            towns = await library_place_reads.photo_towns(
                session, project, [p.photo_key for p in picks]
            )
    period = (
        ''
        if head.start is None or head.end is None
        else print_words.period_words(head.start, head.end)
    )
    return PrintWords(
        title=head.title if title is None or title == head.withheld else title,
        subtitle=head.subtitle,
        period=period,
        places=places,
        chapter_captions=head.chapter_captions,
        photos={p.photo_key: PhotoWords(towns.get(p.photo_key), day_words(p.taken)) for p in picks},
    )
