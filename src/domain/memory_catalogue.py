"""The catalogue of memories: which kinds win a twin, and when a stored memory may be cleaned away.

The build makes every memory the library can make (the daily pick chooses what is shown). Two rules keep
the catalogue tidy:

* **No twins.** The kinds of :data:`CATALOGUE_ORDER` are made in that order. A candidate of a later kind is
  not made when its pool shares more than ``surfacing.max_overlap`` (of the smaller set) with a stored, not
  dismissed memory of an earlier kind whose period overlaps its own: the calendar memory of a holiday wins
  over the event memory of the same days.
* **The clean-up.** A memory is deleted only when the machine suggested it, nobody touched it (no claim on
  it, live or withdrawn: the claim log is append-only and never loses a row), it has no render, it was not
  shown in the last ``stale_days``, no candidate of tonight's build is its subject, and it was last built
  more than ``stale_days`` ago, or was superseded (below). The rule is written once, in SQL
  (``library_memory_writes._MAY_CLEAN``, used by both clean-up statements);
  ``tests/db/test_memory_cleanup.py`` names each reason to keep.
* **A rebuild reconciles, it does not duplicate.** The subject of a trip or an event is the key of the
  entity the event cutting made (:data:`RE_CUT_KINDS`); a new cutting reissues keys, so a stored memory can
  have a subject no candidate of tonight carries while a candidate of tonight holds its photos. Such a stored
  memory, the *orphan*, is suggested and untouched when no claim (live or withdrawn) and no render names it.
  A candidate of the same kind that has no stored memory of its own and holds more than
  ``surfacing.max_overlap`` of an untouched orphan's photos (:func:`supersession`: the best overlap first,
  one orphan for one candidate) takes that memory over: it is rebuilt under the new subject, so its entity
  key and everything that shows it (the surfaced log) stay. An untouched orphan that no candidate can take
  over but one holds beyond the bar (a merge of two events, or a candidate that already has its own memory)
  is superseded: the clean-up deletes it without waiting for ``stale_days`` (not while it was shown in them).
  An orphan a person touched (saved, edited, claimed, rendered) is never deleted or re-keyed; it wins like
  an earlier kind does: a candidate holding more than the bar of its photos is a twin and is not made.

Pure: no database, no clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.memory_scoring import overlap


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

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


RE_CUT_KINDS: Final = ('trip', 'event')
"""The kinds whose subject is the key of an event entity: re-cutting the events reissues it. The other
kinds' subjects are a name, a period or a day, which a build derives again, and a new day's memory of the
same photos is a different memory (an "on this day" for each night)."""


@dataclass(frozen=True)
class Supersession:
    """What tonight's candidates do with the stored memories whose subject is gone."""

    rekeyed: Mapping[str, int]
    """``subject of a candidate: entity key`` of the orphan it takes over."""
    retired: frozenset[int]
    """The orphans no candidate takes over but one holds beyond the bar: the clean-up deletes them."""


def supersession(
    pools: Mapping[str, frozenset[int]],
    fresh: Collection[str],
    orphans: Mapping[int, frozenset[int]],
    max_overlap: float,
) -> Supersession:
    """Match the candidates (``pools``: subject to photos) with the untouched ``orphans`` (entity key to
    photos) they hold more than ``max_overlap`` of the smaller set of. A candidate of ``fresh`` (no stored
    memory of its own) takes over one orphan, the best overlap first (then subject and key, so the match
    does not depend on order), an orphan once. Every other orphan a candidate holds beyond the bar is
    retired."""
    pairs = sorted(
        (-share, subject, key)
        for subject, pool in pools.items()
        for key, photos in orphans.items()
        if (share := overlap(pool, photos)) > max_overlap
    )
    rekeyed: dict[str, int] = {}
    taken: set[int] = set()
    for _share, subject, key in pairs:
        if subject in fresh and subject not in rekeyed and key not in taken:
            rekeyed[subject] = key
            taken.add(key)
    return Supersession(rekeyed, frozenset(key for _s, _subject, key in pairs) - taken)
