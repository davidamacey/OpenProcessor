"""The catalogue of memories: which kinds win a twin, and when a stored memory may be cleaned away.

The build makes every memory the library can make (the daily pick chooses what is shown). Two rules keep
the catalogue tidy:

* **No twins.** The kinds of :data:`CATALOGUE_ORDER` are made in that order. A candidate of a later kind is
  not made when its pool shares more than ``surfacing.max_overlap`` (of the smaller set) with a stored, not
  dismissed memory of an earlier kind whose period overlaps its own: the calendar memory of a holiday wins
  over the event memory of the same days.
* **The clean-up.** A memory is deleted only when :func:`may_clean` holds for it: the machine suggested it,
  nobody touched it (no claim on it, live or withdrawn: the claim log is append-only and never loses a
  row), it has no render, it was not shown in the last ``stale_days``, no candidate of tonight's build is
  its subject, and it was last built more than ``stale_days`` ago. The deciding statement
  (``library_memory_writes.DELETE_CLEANABLE_SQL``) writes the same rule in SQL; the database tests compare
  the two case by case.

Pure: no database, no clock.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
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


@dataclass(frozen=True)
class CleanRow:
    """The facts of one stored memory the clean-up decides on."""

    kind: str
    state: str
    has_claim: bool
    """Any claim on the memory, live or withdrawn: a title, subtitle, note, state, cover, timeline, or a
    photo added or removed (member claims name the memory as their subject)."""
    has_render: bool
    last_surfaced: dt.date | None
    built_at: dt.datetime | None
    candidate_tonight: bool
    """A candidate of tonight's build (twins left out) has this memory's subject."""


def may_clean(row: CleanRow, today: dt.date, stale_days: int, *, now: dt.datetime) -> bool:
    """Whether the clean-up deletes the memory: every reason to keep it is absent. ``today`` is the
    library's day (``memory_surfaced`` is kept by it); ``now`` is the instant ``built_at`` is measured
    from."""
    if row.state != 'suggested' or row.has_claim or row.has_render or row.candidate_tonight:
        return False
    if row.last_surfaced is not None and row.last_surfaced > today - dt.timedelta(days=stale_days):
        return False
    return row.built_at is not None and row.built_at < now - dt.timedelta(days=stale_days)
