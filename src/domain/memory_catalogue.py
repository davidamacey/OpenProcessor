"""The catalogue of memories: which kinds win a twin, and when a stored memory may be cleaned away.

The build makes every memory the library can make (the daily pick chooses what is shown). Two rules keep
the catalogue tidy:

* **No twins.** The kinds of :data:`CATALOGUE_ORDER` are made in that order. A candidate of a later kind is
  not made when its pool shares more than ``surfacing.max_overlap`` (of the smaller set) with a stored, not
  dismissed memory of an earlier kind whose period overlaps its own: the calendar memory of a holiday wins
  over the event memory of the same days.
* **An aggregate does not reuse a picked photo.** The memories of :data:`AGGREGATE_KINDS` (a person, a group, a
  last time together, a trip, the rediscovered photos, a month or a year) are made from photos the memories of
  :data:`PRIMARY_KINDS` (and the aggregates before them in that order) already hold as picks, unless
  they have enough other photos: the choice is made from the pool without them (:func:`yields_to`), and a
  memory with too few distinct moments left is not made. A person is shown a photo once, not in the event, the
  month, the trip and the person's memory alike.
* **The clean-up.** A memory is deleted only when the machine suggested it, nobody touched it (no claim on
  it, live or withdrawn: the claim log is append-only and never loses a row), it has no render, it was not
  shown in the last ``stale_days``, no candidate of tonight's build is its subject, and it was last built
  more than ``stale_days`` ago, or was retired as the twin of a kept memory (below; shown or not). The rule is written once, in SQL
  (``library_memory_writes._MAY_CLEAN``, used by both clean-up statements);
  ``tests/db/test_memory_cleanup.py`` names each reason to keep.
* **A change of the rules reaches every memory.** A suggested memory is rebuilt by every build, so its picks follow
  the rules in force. A rebuild that the rules no longer allow (too few distinct moments, a twin of an earlier
  kind, no eligible photo) is not written, and the memory would keep the picks it was made with; one made under
  an older version of the rules (:func:`rules_are_older`) is retired instead, with the reason it goes
  (:data:`TOO_FEW_MOMENTS`, :data:`SHARES_PHOTOS`, :data:`NO_PHOTOS`), and the clean-up deletes it at once. A memory
  a person touched is kept by the clean-up's own rule, whatever its version.
* **A rebuild reconciles, it does not duplicate.** The subject of a trip or an event is the key of the
  entity the event cutting made (:data:`RE_CUT_KINDS`); a new cutting reissues keys, so a stored memory can
  have a subject no candidate of tonight carries while a candidate of tonight holds its photos. Such a stored
  memory, the *orphan*, is suggested and untouched when no claim (live or withdrawn) and no render names it.
  A candidate of the same kind that has no stored memory of its own and holds more than
  ``surfacing.max_overlap`` of an untouched orphan's photos (:func:`supersession`: the best overlap first,
  one orphan for one candidate) takes that memory over: it is rebuilt under the new subject, so its entity
  key and everything that shows it (the surfaced log) stay. Twins are one memory: when a candidate that has its
  own stored memory also holds an orphan's photos, or two orphans hold one candidate's, the memory that was shown
  stays (the older one when both or neither were) and the other is retired: the clean-up deletes it at once,
  shown or not. The orphan that stays takes the candidate's subject over. A user never sees two identical cards
  and a card they saw is not the one that goes.
  An orphan a person touched (saved, edited, claimed, rendered) is never deleted or re-keyed; it wins like
  an earlier kind does: a candidate holding more than the bar of its photos is a twin and is not made, and it wins every twin test.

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


TOO_FEW_MOMENTS: Final = 'too_few_moments'
"""The rebuild found too few distinct moments (look-alikes and bursts thinned) for a memory."""
SHARES_PHOTOS: Final = 'shares_photos'
"""The rebuild found a memory of an earlier kind holding most of its photos."""
NO_PHOTOS: Final = 'no_photos'
"""The rebuild found no eligible photo left for the memory."""
DUPLICATE: Final = 'duplicate'
"""The memory is the twin of one that stays (:func:`supersession`)."""
NOT_MADE_ANY_MORE: Final = 'not_made_any_more'
"""No candidate of the build has the memory's subject, and it was made under older rules or last built more than
``stale_days`` ago."""


def rules_are_older(stored: str, current: str) -> bool:
    """Whether a memory made under the generator version ``stored`` (``memories/<n>``) was made under older
    rules than ``current``; a version that cannot be read counts as older."""
    try:
        return int(stored.rsplit('/', 1)[1]) < int(current.rsplit('/', 1)[1])
    except (IndexError, ValueError):
        return True


PRIMARY_KINDS: Final = (
    'calendar',
    'birthday',
    'holiday',
    'event',
    'on_this_day',
    'tradition',
    'theme',
    'prompt',
)
"""The kinds that are a memory in their own right: an aggregate never takes their picks."""
AGGREGATE_KINDS: Final = ('trip', 'person', 'group', 'last_seen', 'rediscover', 'period')
"""The kinds made from photos that other memories also hold, in the order they give way to each other."""


def yields_to(kind: str) -> frozenset[str]:
    """The kinds whose picks a memory of ``kind`` leaves alone: all primary kinds and the aggregates before
    it for an aggregate, none for any other kind."""
    if kind not in AGGREGATE_KINDS:
        return frozenset()
    return frozenset((*PRIMARY_KINDS, *AGGREGATE_KINDS[: AGGREGATE_KINDS.index(kind)]))


RE_CUT_KINDS: Final = ('trip', 'event')
"""The kinds whose subject is the key of an event entity: re-cutting the events reissues it. The other
kinds' subjects are a name, a period or a day, which a build derives again, and a new day's memory of the
same photos is a different memory (an "on this day" for each night)."""


@dataclass(frozen=True)
class Supersession:
    """What tonight's candidates do with the stored memories whose subject is gone."""

    rekeyed: Mapping[str, int]
    """``subject of a candidate: entity key`` of the stored memory that carries the subject from now on."""
    retired: frozenset[int]
    """The untouched memories that are the twin of a kept one: the clean-up deletes them at once."""


def supersession(
    pools: Mapping[str, frozenset[int]],
    fresh: Collection[str],
    orphans: Mapping[int, frozenset[int]],
    max_overlap: float,
    *,
    own: Mapping[str, int],
    surfaced: Collection[int],
) -> Supersession:
    """Match the candidates (``pools``: subject to photos) with the untouched ``orphans`` (entity key to
    photos) they hold more than ``max_overlap`` of the smaller set of, and keep one memory of each set of
    twins.

    A candidate of ``fresh`` (no stored memory of its own) takes over one orphan, the best overlap first
    (then the shown one, the older one, then the subject, so the match does not depend on order), an orphan
    once. A candidate with an untouched stored memory of its own (``own``: subject to entity key; a memory a
    person touched is not in it, and wins) and orphans beyond the bar has its twins decided: the memory
    among them that was shown (``surfaced``: entity keys ever surfaced) stays, the older one when both or
    neither were shown, and the stored memory is retired when an orphan stays (the orphan takes the subject:
    its entity key and surfaced log are kept). Every orphan left over that a candidate holds beyond the bar
    is retired."""
    pairs = sorted(
        (-share, key not in surfaced, key, subject)
        for subject, pool in pools.items()
        for key, photos in orphans.items()
        if (share := overlap(pool, photos)) > max_overlap
    )
    rekeyed: dict[str, int] = {}
    taken: set[int] = set()
    for _share, _unseen, key, subject in pairs:
        if subject in fresh and subject not in rekeyed and key not in taken:
            rekeyed[subject] = key
            taken.add(key)
    retired: set[int] = set()
    for subject, mine in sorted(own.items()):
        rivals = {key for _s, _u, key, who in pairs if who == subject and key not in taken}
        survivor = min(rivals | {mine}, key=lambda key: (key not in surfaced, key))
        if survivor != mine:
            rekeyed[subject] = survivor
            taken.add(survivor)
            retired.add(mine)
    return Supersession(
        rekeyed, frozenset(key for _s, _u, key, _subject in pairs) - taken | retired
    )
