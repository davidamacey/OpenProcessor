"""Where a memory's title comes from: the ordered list :data:`TITLE_SOURCES`.

The first source that answers wins and names itself in ``memory_details.title_source``. The list holds
the template table only; the sources lane L-C3b adds (a calendar entry, a holiday, a birthday, the small
model) go in front of it, one line each, and answer ``None`` when they have nothing to say. The table
always answers, so a memory is never left without a title.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.memory_titles import fill_title


if TYPE_CHECKING:
    from src.services.library.memories.candidates import Candidate


@dataclass(frozen=True)
class TitleFacts:
    """What a source may use: the facts the title table fills from (``month``, ``year``, ``days``, ``n``,
    ``place``, ``person``, ``people``), the chosen variant, the event kind the meanings found, the title
    table and its language."""

    facts: Mapping[str, Any]
    variant: str
    event_kind: str | None
    templates: Mapping[str, Any]
    language: str


type TitleSource = Callable[[Candidate, TitleFacts], Awaitable[tuple[str, str] | None]]
"""``(title, title_source)`` or ``None`` when the source has no title for the candidate."""


async def from_table(candidate: Candidate, t: TitleFacts) -> tuple[str, str]:
    """The template table's row for the memory kind, event kind and variant."""
    title = fill_title(candidate.kind, t.event_kind, t.variant, t.facts, t.templates, t.language)
    return title, 'template'


TITLE_SOURCES: tuple[TitleSource, ...] = (from_table,)


async def title_of(candidate: Candidate, t: TitleFacts) -> tuple[str, str]:
    """The title and its source from the first source that answers.

    Raises:
        RuntimeError: no source answered (the table, last in the list, always does).
    """
    for source in TITLE_SOURCES:
        found = await source(candidate, t)
        if found is not None:
            return found
    msg = f'no title source answered for the {candidate.kind} memory {candidate.subject}'
    raise RuntimeError(msg)
