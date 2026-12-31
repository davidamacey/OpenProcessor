"""Whether the library's meanings are on, and why not: derived from the document and the primary frame
space, never stored (INTERFACE section 12).

Meanings are on when the library has a document ``default``, a primary frame space, and at least one
meaning the model can score (an entry of its own for the model, or the encoder's phrase floor). Otherwise
they are off and the answer says which of the three is missing, in words the screen shows as they are.
The screen calls them "things", so no served sentence says "meaning".
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import embedding_spaces, meaning_reads as reads
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.search_floor import floor_key
from src.schemas.curation.library_meanings import MeaningStatus
from src.services.library import settings
from src.services.library.meanings import document


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.meanings import Limits


@dataclass(frozen=True)
class Current:
    """What the library's meanings are right now: the document, the image model's ``key@version``, the
    limits each meaning is judged by for it, and the language of the words served."""

    loaded: document.LoadedSet | None
    model: str | None
    limits: dict[str, Limits | None]
    language: str

    @property
    def on(self) -> bool:
        return (
            self.loaded is not None
            and self.model is not None
            and any(limits is not None for limits in self.limits.values())
        )


async def current(
    session: AsyncSession, project: uuid.UUID, loaded: document.LoadedSet | None
) -> Current:
    """Read the model and the language (the session is inside ``project_tx``); ``loaded`` is the
    document, read before the session was used."""
    space = await embedding_spaces.get_primary_space(session, project, Target.FRAME)
    version = (
        None
        if space is None
        else await embedding_spaces.get_model_version_by_id(session, space.model_version_id)
    )
    model = None if version is None else floor_key(version.model_key, version.version)
    return Current(
        loaded,
        model,
        {} if loaded is None or model is None else document.limits_for(loaded.body, model),
        (await settings.read_values(session, project)).language or document.FALLBACK_LANGUAGE,
    )


async def read_current(session: AsyncSession, project: uuid.UUID) -> Current:
    """:func:`current` with its own document read and transaction."""
    loaded = await document.load_set()
    async with project_tx(session, project):
        return await current(session, project, loaded)


async def meanings_on(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether meanings are on: what a created output passes to ``utility_clause``."""
    return (await read_current(session, project)).on


def reason_of(cur: Current) -> str:
    if cur.loaded is None:
        return 'Things are off: this library has no set of things yet.'
    if cur.model is None:
        return 'Things are off: this library has no image model.'
    if not cur.on:
        return "Things are off: this library's image model has not been measured yet."
    missing = document.n_not_measured(cur.loaded.body, cur.model)
    if missing == 0:
        return "Things are measured for this library's image model."
    return (
        f'Things are on. {missing} of {len(cur.loaded.body.meanings)} may be less exact: '
        "this library's image model has not been measured for them yet."
    )


def _stamp(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


async def meanings_status(session: AsyncSession, project: uuid.UUID) -> MeaningStatus:
    """The answer of ``GET {L}/meanings/status``."""
    loaded = await document.load_set()
    async with project_tx(session, project):
        cur = await current(session, project, loaded)
        last = await reads.last_meaning_write(session, project)
    body = None if cur.loaded is None else cur.loaded.body
    return MeaningStatus(
        state='on' if cur.on else 'off',
        reason=reason_of(cur),
        model=cur.model if cur.on else None,
        n_meanings=0 if body is None else len(body.meanings),
        n_not_measured=0
        if body is None or cur.model is None
        else document.n_not_measured(body, cur.model),
        last_run_at=_stamp(last),
    )


__all__ = ['Current', 'current', 'meanings_on', 'meanings_status', 'read_current', 'reason_of']
