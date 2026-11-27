"""The catalogue of memories: which kinds win a twin.

The build makes every memory the library can make (the daily pick chooses what is shown). One rule keeps
twins out:

* **No twins.** The kinds of :data:`CATALOGUE_ORDER` are made in that order. A candidate of a later kind is
  not made when its pool shares more than ``surfacing.max_overlap`` (of the smaller set) with a stored, not
  dismissed memory of an earlier kind whose period overlaps its own: the calendar memory of a holiday wins
  over the event memory of the same days.

Pure: no database, no clock.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.memory_scoring import overlap


if TYPE_CHECKING:
    from collections.abc import Iterable

CATALOGUE_ORDER: Final = ('calendar', 'birthday', 'holiday', 'trip', 'event')
"""The kinds that can be twins, the winner first; their slices run first and in this order."""


def earlier_kinds(kind: str) -> tuple[str, ...]:
    """The kinds of :data:`CATALOGUE_ORDER` that win over ``kind`` (none for a kind outside the order)."""
    if kind not in CATALOGUE_ORDER:
        return ()
    return CATALOGUE_ORDER[: CATALOGUE_ORDER.index(kind)]


def is_twin(
    pool: frozenset[int], earlier_sets: Iterable[frozenset[int]], max_overlap: float
) -> bool:
    """Whether ``pool`` shares more than ``max_overlap`` of the smaller set with any of ``earlier_sets``
    (the photos of the stored memories of earlier kinds whose period overlaps the candidate's)."""
    return any(overlap(pool, photos) > max_overlap for photos in earlier_sets)
