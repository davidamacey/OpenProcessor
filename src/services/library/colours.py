"""The colours a library can be searched by, with how many photos have none read yet, and the list of
the photos that clearly show one colour, strongest first.

The words come from the palette (:mod:`src.domain.colours`), never from the screen. Colours are counted
by the engine's ``signals`` branch at ingest, and no job re-runs that branch on a stored photo, so a
photo ingested before colours were read has none until it is ingested again: the answer says how many,
and says so in a sentence (capped, so a library with none yet is not walked to the end).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_colours
from src.db.session import project_tx
from src.domain.colours import PALETTE, index_of
from src.schemas.curation.library_search import (
    ColourChoice,
    ColourChoices,
    ColourPhotos,
    ColourPhotosQuery,
)
from src.services.library import list_pages, query, timeline


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

#: The most photos counted without colours; more is served as "at least".
WITHOUT_COLOURS_CAP = 100_000


def without_colours_sentence(n: int, *, capped: bool) -> str:
    """What to tell the person about the ``n`` photos with no colours (``capped``: at least ``n``)."""
    if n == 0:
        return 'Every photo has its colors. Pick a color to find photos where it stands out.'
    if n == 1:
        return '1 photo has no colors yet; ingest it again to give it some.'
    lead = 'At least ' if capped else ''
    return f'{lead}{n:,} photos have no colors yet; ingest them again to give them some.'


async def colour_choices(session: AsyncSession, project: uuid.UUID) -> ColourChoices:
    """The colours of the ``colour`` filter and the photos that have none."""
    found = await library_colours.photos_without_colours(session, project, WITHOUT_COLOURS_CAP)
    capped = found > WITHOUT_COLOURS_CAP
    n = min(found, WITHOUT_COLOURS_CAP)
    return ColourChoices(
        colours=[ColourChoice(name=c.name, label=c.label, swatch=c.swatch) for c in PALETTE],
        without_colours=n,
        without_colours_capped=capped,
        sentence=without_colours_sentence(n, capped=capped),
    )


async def ranked_photos(
    session: AsyncSession, project: uuid.UUID, colour: str, q: ColourPhotosQuery
) -> ColourPhotos:
    """One page of the photos that show ``colour``, strongest first (``ix_photo_colours_strength``), inside
    the library filter and the library's default views. The list is read by the ``colour`` order, whose join
    is its membership and its count.

    Raises:
        ValueError: ``colour`` is not a served colour, or the filter names a colour too (400 or 422).
        CursorError: a cursor of another list (400).
        FilterNotMovedError: a pending field (400).
    """
    index = index_of(colour)
    if q.colour:
        msg = 'colour: the colour of this list is in the path; leave the colour term out'  # uk-ok: names the term
        raise ValueError(msg)
    async with project_tx(session, project):
        asked = timeline.filter_of(q)
        scope = await timeline.scope_for(session, project, asked)
        narrowed = timeline.defaulted(scope, asked)
        page = await list_pages.counted_tiles(
            session,
            scope,
            query.ListSpec(narrowed, 'colour', order_key=index),
            cursor=q.cursor,
            limit=q.limit,
        )
    return ColourPhotos(
        colour=colour, photos=page.photos, next_cursor=page.next_cursor, **page.total
    )
