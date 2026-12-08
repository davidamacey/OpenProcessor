"""The ``meanings`` field of the event and memory detail answers (INTERFACE section 12, "Detail answers").

Both are lists of the stored matches with the served label, best score first, at most
:data:`~src.schemas.curation.library_create.MAX_DETAIL_MEANINGS`, and ``[]`` while meanings are off. An
event's are its ``event_meanings`` rows (statement R6, with the share of its photos that match alone); a
memory's are the meanings its first photos match (statement R4), with the best score any of them has and
no share. Each call opens its own transaction, so the caller closes its own first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import meaning_reads as reads
from src.db.session import project_tx
from src.schemas.curation.library_create import MAX_DETAIL_MEANINGS, EventMeaning
from src.services.library.meanings import browse, document, status


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MEMORY_PHOTOS: Final = 200
"""The member photos of a memory whose matches its answer lists."""


def _item(
    loaded: document.LoadedSet | None,
    language: str,
    row: reads.EventMeaningRow | reads.PhotoMeaningRow,
    score: float,
    share: float | None,
) -> EventMeaning:
    return EventMeaning(
        meaning_id=row.entity_id,
        name=row.name,
        label=document.label_of(
            None if loaded is None else loaded.entry(row.name), row.name, language
        ),
        kind=row.meaning_kind,
        score=score,
        share=share,
    )


async def of_event(session: AsyncSession, project: uuid.UUID, event_key: int) -> list[EventMeaning]:
    """The meanings an event or trip matches."""
    loaded = await document.load_set()
    async with project_tx(session, project):
        cur = await status.current(session, project, loaded)
        if not cur.on:
            return []
        rows = (await reads.meanings_of_events(session, [event_key])).get(event_key, [])
    return [_item(loaded, cur.language, r, r.score, r.share) for r in rows[:MAX_DETAIL_MEANINGS]]


async def of_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[EventMeaning]:
    """The meanings the first :data:`MEMORY_PHOTOS` of ``photo_keys`` match, each at the best score one
    of those photos has (a match a person added has none and counts as 0)."""
    loaded = await document.load_set()
    async with project_tx(session, project):
        cur = await status.current(session, project, loaded)
        if not cur.on:
            return []
        held = await reads.meanings_of_photos(
            session, project, list(photo_keys[:MEMORY_PHOTOS]), list(browse.ALL_KINDS)
        )
    best: dict[int, tuple[float, reads.PhotoMeaningRow]] = {}
    for rows in held.values():
        for r in rows:
            score = 0.0 if r.weight is None else r.weight
            if r.entity_key not in best or score > best[r.entity_key][0]:
                best[r.entity_key] = (score, r)
    ranked = sorted(best.values(), key=lambda b: (-b[0], b[1].entity_key))
    return [
        _item(loaded, cur.language, r, score, None) for score, r in ranked[:MAX_DETAIL_MEANINGS]
    ]


__all__ = ['MEMORY_PHOTOS', 'of_event', 'of_photos']
