"""The colours a library can be searched by, with how many photos have none read yet.

The words come from the palette (:mod:`src.domain.colours`), never from the screen. Colours are counted
by the engine's ``signals`` branch at ingest, and no job re-runs that branch on a stored photo, so a
photo ingested before colours were read has none until it is ingested again: the answer says how many,
and says so in a sentence (capped, so a library with none yet is not walked to the end).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_colours
from src.domain.colours import PALETTE
from src.schemas.curation.library_search import ColourChoice, ColourChoices


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

#: The most photos counted without colours; more is served as "at least".
WITHOUT_COLOURS_CAP = 100_000


def without_colours_sentence(n: int, *, capped: bool) -> str:
    """What to tell the person about the ``n`` photos with no colours (``capped``: at least ``n``)."""
    if n == 0:
        return 'Every photo has its colours.'
    if n == 1:
        return '1 photo has no colours yet; ingest it again to give it some.'
    lead = 'At least ' if capped else ''
    return f'{lead}{n:,} photos have no colours yet; ingest them again to give them some.'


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
