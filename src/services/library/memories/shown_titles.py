"""A stored memory title as the location policy lets it be served.

A title made before the policy was tightened may name a town. The stored ones are rewritten once the events are cut
again (:mod:`~src.services.library.memories.retitle`), which a large import can hold back for long, so until that cut
is recorded every read asks here (:attr:`~src.domain.place_names.PlaceNames.stored_titles`). A title the table made
with a place becomes the same row without it; a hosted model's title cannot be read back and becomes the table's plain
one; a calendar entry's own title is not from a photo's position and stays, as does a title a person typed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from src.domain.memory_titles import load_templates, plain_title, without_place
from src.services.library import event_places, settings as library_settings


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


class TitledRow(Protocol):
    """What of a memory's row says which title it has. ``name`` is served; ``machine_name`` is the generator's."""

    @property
    def name(self) -> str | None: ...
    @property
    def machine_name(self) -> str | None: ...
    @property
    def kind(self) -> str | None: ...
    @property
    def title_source(self) -> str | None: ...
    @property
    def period_start(self) -> dt.date | None: ...


def title_without_place(
    kind: str, title_source: str, day: dt.date, title: str, templates: Mapping[str, Any]
) -> str | None:
    """The generator's title ``title`` without its place; ``None`` for one that stays as it is."""
    if title_source == 'calendar':
        return None
    if title_source == 'vlm':
        return plain_title(kind, None, {}, day, templates)
    return without_place(kind, title, day, templates)


@dataclass(frozen=True)
class ShownTitles:
    """The titles of a library's memories as they may be served now. ``templates`` is ``None`` while every stored
    title may be served as it is."""

    templates: Mapping[str, Any] | None

    @property
    def as_stored(self) -> bool:
        """Whether every stored title may be served, searched and carried on as it is."""
        return self.templates is None

    def _made(self, row: TitledRow) -> str | None:
        """The generator's title of the memory without its place; ``None`` when the stored one may be served."""
        if (
            self.templates is None
            or row.machine_name is None
            or row.kind is None
            or row.title_source is None
            or row.period_start is None
        ):
            return None
        return title_without_place(
            row.kind, row.title_source, row.period_start, row.machine_name, self.templates
        )

    def title(self, row: TitledRow) -> str:
        """The memory's title."""
        made = self._made(row)
        if made is None or row.name != row.machine_name:
            return row.name or ''
        return made

    def chapter(self, row: TitledRow, title: str, *, only: bool) -> str:
        """The title of a chapter of the memory: a chapter titled as the generator titled the memory, and the
        ``only`` chapter of a memory, follow the generator's title."""
        made = self._made(row)
        if made is None or not (only or title == row.machine_name):
            return title
        return made


async def shown_titles(session: AsyncSession, project: uuid.UUID) -> ShownTitles:
    """The :class:`ShownTitles` of the project; the session is inside ``project_tx``."""
    if (await event_places.names_now(session, project)).stored_titles:
        return ShownTitles(None)
    values = await library_settings.read_values(session, project)
    return ShownTitles(load_templates(values.language))


__all__ = ['ShownTitles', 'TitledRow', 'shown_titles', 'title_without_place']
