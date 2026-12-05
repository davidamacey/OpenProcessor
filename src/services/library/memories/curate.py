"""What a memory is chosen from: its pool without the weakest photos by look score (a floor, before the
diversity of the choice can pull the odd frames in) and with the look-alikes and the bursts thinned, and how
many photos it holds. A photo with no frame vector is still judged (by the clock for bursts, kept by the
floor), so a few photos not yet embedded never switch the rules off for the rest.

A memory is not filled to a standard length: its length follows its distinct moments (the photos left after
:func:`~src.domain.memory_selection.thin_lookalikes`), and a memory of any kind with too few of them is not
made at all (``minimums.event_moments``): volume alone lets a burst of one scene through. The same holds for
a memory with no photo that can be its cover, and for a routine single day (``minimums.day_moments``). A
month is chosen from the photos of its standout events and the best of the rest, not from all its photos.
Pure: the numbers are the ``memories_profile``'s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.memory_selection import (
    Shot,
    can_cover,
    drop_weak,
    lookalike_cosine,
    memory_length,
    standout_pool,
    thin_lookalikes,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.schemas.curation.memories_profile import MemoriesProfileBody


@dataclass(frozen=True)
class Curation:
    """The distinct moments a memory is chosen from (time order) and how many photos it holds."""

    moments: list[Shot]
    total: int
    dull: bool
    """Too few distinct moments (``minimums.event_moments``, or ``minimums.day_moments`` for a routine day),
    or none that can be a cover: not a memory."""
    unembedded: int = 0
    """Photos of the pool with no frame vector: nothing says they are distinct beyond the clock, so the build
    logs the count (a library whose embeddings are still being made)."""


def curate(
    pool: Sequence[Shot],
    days: int,
    profile: MemoriesProfileBody,
    featured: frozenset[int] | None = None,
    *,
    frame_space: str | None,
    routine: bool = False,
) -> Curation:
    """The moments of ``pool`` and the length of the memory over ``days`` calendar days. A
    ``featured`` set (the photos of a month's standout events; empty for a month with none) narrows the pool
    to those and the best of the rest first, so the same floor and thinning apply to the picks of the
    events and not to every photo of the month. ``routine``: nothing but its photo count makes the event
    stand out; a single such day needs ``minimums.day_moments`` distinct moments. ``frame_space`` is the key of the
    space the shots' vectors are from (``None`` when the library has none): it sets the look-alike cosine."""
    n = profile.selection
    unembedded = sum(1 for s in pool if s.vector is None)
    if featured is not None:
        pool = standout_pool(pool, featured, n.period_rest_share)
    moments = thin_lookalikes(
        drop_weak(pool, n.look_floor, n.look_floor_face),
        lookalike_cosine(frame_space, n.lookalike_cosine),
        n.burst_seconds,
    )
    floor = (
        profile.minimums.day_moments if routine and days <= 1 else profile.minimums.event_moments
    )
    dull = len(moments) < floor or not any(can_cover(s) for s in moments)
    total = memory_length(n.photos, n.photos_per_extra_day, n.photos_max, len(moments), days)
    return Curation(moments, total, dull, unembedded)
