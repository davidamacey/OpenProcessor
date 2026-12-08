"""Group mode: which events (and trips) match a meaning of mode ``group``.

An event is judged on the L2-normalised mean vector of its photos (the rule of
:func:`src.domain.meanings.group_matches`): it matches when the cosine of that mean with the meaning's
phrases reaches the group threshold and at least ``min_share`` of its photos already match the meaning
alone. A photo that matches alone is a stored match of the meaning (its edge folded into
``membership_state``), so a person's removal counts here too. An event of fewer than :data:`MIN_PHOTOS`
photos is not judged. The matches are rows of ``event_meanings``; only the rows that differ are written.

The mean is made by the database (``avg`` of the vector table, statement B6), never by reading every
member vector. Each step is its own transaction and no session is open while the numbers are made.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from src.db.repos import event_judge_work, meaning_reads as reads
from src.db.repos.meaning_writes import replace_event_meanings
from src.db.session import async_session_factory, project_tx
from src.domain.meanings import group_matches


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from src.db.repos.meaning_writes import Pair

MIN_PHOTOS: Final = 5
"""An event of fewer photos is not judged: a mean of two or three photos says little."""
EVENT_CHUNK: Final = 200


@dataclass(frozen=True)
class GroupMeaning:
    """A meaning of mode ``group`` as the judge needs it."""

    entity_key: int
    phrases: np.ndarray
    group: float
    min_share: float


def judge(
    means: Mapping[int, reads.EventMean],
    alone: Mapping[Pair, int],
    meanings: Sequence[GroupMeaning],
) -> dict[Pair, tuple[float, float]]:
    """The ``(event key, meaning key)`` pairs that match, with their ``(score, share)``.

    ``means`` holds each event's mean vector and photo count, ``alone`` the number of an event's
    photos that are stored matches of a meaning (keyed ``(event key, meaning key)``)."""
    matched: dict[Pair, tuple[float, float]] = {}
    for event, mean in means.items():
        if mean.n < MIN_PHOTOS:
            continue
        for m in meanings:
            flags = np.zeros(mean.n, dtype=bool)
            flags[: alone.get((event, m.entity_key), 0)] = True
            result = group_matches(
                mean.vector[None, :],
                m.phrases,
                flags,
                group_threshold=m.group,
                min_share=m.min_share,
            )
            if result.matched:
                matched[(event, m.entity_key)] = (result.score, result.share)
    return matched


async def judge_events_of(
    project: uuid.UUID,
    *,
    analyser_id: int,
    vector_table: str,
    meanings: Sequence[GroupMeaning],
    photo_keys: Sequence[int],
) -> int:
    """Judge every event and trip that holds one of ``photo_keys`` and store the difference; the
    ``event_meanings`` rows written or removed."""
    if not meanings or not photo_keys:
        return 0
    async with async_session_factory()() as session, project_tx(session, project):
        events = await reads.events_of_photos(session, project, photo_keys)
    changed = 0
    for start in range(0, len(events), EVENT_CHUNK):
        chunk = events[start : start + EVENT_CHUNK]
        async with async_session_factory()() as session, project_tx(session, project):
            means = await reads.event_means(session, project, vector_table, chunk)
            alone = await reads.alone_counts(
                session, project, chunk, [m.entity_key for m in meanings]
            )
        matched = await asyncio.to_thread(judge, means, alone, meanings)
        async with async_session_factory()() as session, project_tx(session, project):
            written = await replace_event_meanings(
                session, project, analyser_id=analyser_id, event_keys=chunk, wanted=matched
            )
        changed += written.written + written.removed
    return changed


WAITING_PAGE: Final = 1_000


async def judge_waiting_events(
    project: uuid.UUID,
    *,
    analyser_id: int,
    vector_table: str,
    meanings: Sequence[GroupMeaning],
) -> int:
    """Judge the events the events job changed since they were last judged and close their rows; the
    ``event_meanings`` rows written or removed.

    An event whose photos were all matched before the event existed (or changed) is never reached by
    the photo work list; the events job opens a row on one of its photos
    (:mod:`src.db.repos.event_judge_work`) and this reads those rows. A row is closed after its events
    are judged, and only if it was not reopened meanwhile, so a killed run leaves it for the next."""
    changed = 0
    after = 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await event_judge_work.waiting(
                session, project, after_photo_key=after, limit=WAITING_PAGE
            )
        if not page:
            return changed
        changed += await judge_events_of(
            project,
            analyser_id=analyser_id,
            vector_table=vector_table,
            meanings=meanings,
            photo_keys=[w.photo_key for w in page],
        )
        async with async_session_factory()() as session, project_tx(session, project):
            await event_judge_work.close_seen(session, project, page)
        after = page[-1].photo_key


__all__ = [
    'EVENT_CHUNK',
    'MIN_PHOTOS',
    'WAITING_PAGE',
    'GroupMeaning',
    'judge',
    'judge_events_of',
    'judge_waiting_events',
]
