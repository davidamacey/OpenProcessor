"""Where a memory's title comes from: the ordered list :data:`TITLE_SOURCES`.

The first source that answers wins and names itself in ``memory_details.title_source``: an accepted calendar
entry that is not private, a holiday, a birthday, the opt-in hosted model, then the template table (a
person's own edit is a claim over all of them). Each source before the table answers ``None`` when it has
nothing to say (``titles.py``). The table always answers, so a memory is never left without a title.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.memory_titles import fill_title
from src.services.library.memories import titles


if TYPE_CHECKING:
    from src.services.library.memories.candidates import Candidate


@dataclass(frozen=True)
class TitleFacts:
    """What a source may use: the facts the title table fills from (``month``, ``year``, ``days``, ``n``,
    ``place``, ``person``, ``people``), the chosen variant, the event kind the meanings found, the title
    table and its language. ``vlm_titles`` is the library setting; ``sheet`` is the text-only fact sheet of
    a hosted request, present only when the library chose the hosted option (``titles.fact_sheet``);
    ``kept`` is the title a hosted model already gave this stored memory."""

    facts: Mapping[str, Any]
    variant: str
    event_kind: str | None
    templates: Mapping[str, Any]
    language: str
    vlm_titles: str = 'off'
    sheet: Mapping[str, str] | None = None
    kept: str | None = None


type TitleSource = Callable[[Candidate, TitleFacts], Awaitable[tuple[str, str] | None]]
"""``(title, title_source)`` or ``None`` when the source has no title for the candidate."""


async def from_table(candidate: Candidate, t: TitleFacts) -> tuple[str, str]:
    """The template table's row for the memory kind, event kind and variant."""
    title = fill_title(candidate.kind, t.event_kind, t.variant, t.facts, t.templates, t.language)
    return title, 'template'


TITLE_SOURCES: tuple[TitleSource, ...] = (
    titles.calendar_source,
    titles.holiday_source,
    titles.birthday_source,
    titles.hosted_source,
    from_table,
)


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
