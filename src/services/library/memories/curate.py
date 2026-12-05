"""What a memory is chosen from: its pool without the weakest photos by look score (a floor, before the
diversity of the choice can pull the odd frames in) and with the look-alikes thinned, and how many photos it
holds.

A memory is not filled to a standard length: its length follows its distinct moments (the photos left after
:func:`~src.domain.memory_selection.thin_lookalikes`), and an event or trip with too few of them is not made at
all (``minimums.event_moments``): volume alone lets a burst of one scene through. A month is chosen from
the photos of its standout events and the best of the rest, not from all its photos. Pure: the numbers are the
``memories_profile``'s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.memory_selection import (
    Shot,
    drop_weak,
    memory_length,
    standout_pool,
    thin_lookalikes,
)
from src.services.library.memories.candidate_types import ENTITY_KINDS


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.schemas.curation.memories_profile import MemoriesProfileBody


@dataclass(frozen=True)
class Curation:
    """The distinct moments a memory is chosen from (time order) and how many photos it holds."""

    moments: list[Shot]
    total: int
    dull: bool
    """An event or trip with fewer distinct moments than ``minimums.event_moments``: not a memory."""


def curate(
    pool: Sequence[Shot],
    kind: str,
    days: int,
    profile: MemoriesProfileBody,
    featured: frozenset[int] | None = None,
) -> Curation:
    """The moments of ``pool`` and the length of the memory of ``kind`` over ``days`` calendar days. A
    ``featured`` set (the photos of a month's standout events; empty for a month with none) narrows the pool
    to those and the best of the rest first, so the same floor and thinning apply to the picks of the
    events and not to every photo of the month."""
    n = profile.selection
    if featured is not None:
        pool = standout_pool(pool, featured, n.period_rest_share)
    moments = thin_lookalikes(drop_weak(pool, n.look_floor, n.look_floor_face), n.lookalike_cosine)
    dull = kind in ENTITY_KINDS and len(moments) < profile.minimums.event_moments
    total = memory_length(n.photos, n.photos_per_extra_day, n.photos_max, len(moments), days)
    return Curation(moments, total, dull)
