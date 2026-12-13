"""The RAW+JPEG rule: a camera RAW and a still of the same shot that the bundle rule did not join.

A RAW beside a still of its stem in one folder is already one photo whose member file is the RAW
(``src/services/library/metadata/bundles.py``). This rule is for the pairs that rule cannot see: two card
slots copied into two folders, files renamed on import, a phone's DNG and HEIC in different albums. Two
photos are a pair when

1. one original is a camera RAW and the other a JPEG or HEIF still (:func:`original_kind`, read from the name
   of the original: ``photos.source_identifier``, else ``storage_key``);
2. they come from one camera body (:func:`same_body`);
3. their effective capture times are one moment (:func:`same_moment`: the same second, and the same
   subsecond when both carry one);
4. the displayed aspects agree within :data:`ASPECT_TOLERANCE` (:func:`same_aspect`), or else the image
   vectors have a cosine at or above the encoder's edited-copy cut (:func:`confirmed`);
5. a pair a person broke is no pair (:func:`without_broken`);
6. each is the only candidate of the other (:func:`unambiguous`): two stills or two RAWs of one second that no
   subsecond separates are no pair at all (fail closed), and the miss is counted.

Nothing here reads the database. The cover of a pair is its still.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final, Literal

from src.domain.accepted_formats import ROWS
from src.domain.near_dup import order_pair
from src.domain.raw_formats import RAW_SUFFIXES


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence

RAW_PAIR: Final = 'raw_pair'
"""The stack reason (``near_dup_groups.reason``) of a RAW and its still."""
ASPECT_TOLERANCE: Final = 0.01
"""Two displayed aspects (width over height) agree when they differ by at most this share of the still's."""
_STILL_MEDIA_TYPES: Final = frozenset({'image/jpeg', 'image/heic', 'image/heif'})
STILL_SUFFIXES: Final[tuple[str, ...]] = tuple(
    r.extension for r in ROWS if r.kind == 'photo' and r.media_type in _STILL_MEDIA_TYPES
)
"""The JPEG and HEIF family of the one table of accepted file types (``examples/formats/accepted.tsv``)."""

Kind = Literal['raw', 'still']
Pair = tuple[int, int]
"""``(raw photo_key, still photo_key)``."""


@dataclass(frozen=True)
class Facts:
    """What the rule reads of one photo: its name, effective capture time, body and displayed size."""

    photo_key: int
    name: str
    taken: dt.datetime
    subsecond: bool
    """``photo_capture.time_precision`` is ``subsecond``: ``taken`` carries the fraction of a second."""
    serial: str | None
    make: str | None
    model: str | None
    width: int
    height: int
    """The displayed size (``photos.width``, ``height``: the orientation is already applied)."""


@dataclass(frozen=True)
class Matched:
    """The pairs that stand (``raw -> still``) and how many RAWs had a candidate but no unique one."""

    matched: dict[int, int]
    ambiguous: int


@dataclass(frozen=True)
class Resolved:
    """The pairs to write, ``raw -> (still, cosine)``, and the counts of those not written."""

    best: dict[int, tuple[int, float]]
    ambiguous: int
    """RAWs with a candidate and no unique one."""
    unscored: int
    """Confirmed pairs with no stored vector for one side: the group row needs their cosine."""


def original_kind(name: str) -> Kind | None:
    """``raw`` or ``still`` by the suffix of the original's name (any case, an object-store ``#etag``
    fragment ignored); ``None`` for any other file, a TIFF included (its content says whether it is a RAW)."""
    suffix = PurePosixPath(name.split('#', 1)[0]).suffix.lower()
    if suffix in RAW_SUFFIXES:
        return 'raw'
    if suffix in STILL_SUFFIXES:
        return 'still'
    return None


def same_body(a: Facts, b: Facts) -> bool:
    """Equal serial numbers when both photos have one; else equal, non-empty make and model."""
    if a.serial and b.serial:
        return a.serial == b.serial
    return bool(a.make and a.model) and (a.make, a.model) == (b.make, b.model)


def same_moment(a: Facts, b: Facts) -> bool:
    """The same second; and the same instant when both carry a subsecond."""
    if a.subsecond and b.subsecond:
        return a.taken == b.taken
    return a.taken.replace(microsecond=0) == b.taken.replace(microsecond=0)


def same_aspect(raw: Facts, still: Facts) -> bool:
    """The displayed aspects agree within :data:`ASPECT_TOLERANCE`."""
    return abs(raw.width / raw.height - still.width / still.height) <= ASPECT_TOLERANCE * (
        still.width / still.height
    )


def _ordered(a: Facts, b: Facts) -> Pair | None:
    kinds = (original_kind(a.name), original_kind(b.name))
    if kinds == ('raw', 'still'):
        return a.photo_key, b.photo_key
    if kinds == ('still', 'raw'):
        return b.photo_key, a.photo_key
    return None


def holds_pair(members: Iterable[Facts]) -> bool:
    """Whether two of ``members`` pass the first three tests: a RAW and a still of one body and one
    moment. A stack that holds such a pair is one shot in two files, whatever its reason says."""
    found = list(members)
    return any(
        _ordered(a, b) is not None and same_body(a, b) and same_moment(a, b)
        for i, a in enumerate(found)
        for b in found[i + 1 :]
    )


def candidate_pairs(facts: Mapping[int, Facts], pairs: Iterable[tuple[int, int]]) -> list[Pair]:
    """The ``(raw, still)`` pairs of the photo pairs ``pairs`` (in either order) that pass the first three
    tests, each once, in key order. A photo with no entry in ``facts`` takes no part."""
    found: set[Pair] = set()
    for first, second in pairs:
        a, b = facts.get(first), facts.get(second)
        if a is None or b is None:
            continue
        ordered = _ordered(a, b)
        if ordered is not None and same_body(a, b) and same_moment(a, b):
            found.add(ordered)
    return sorted(found)


def without_broken(pairs: Sequence[Pair], decisions: Mapping[tuple[int, int], str]) -> list[Pair]:
    """``pairs`` less those a person broke (a ``different`` verdict on the two photos, keyed as
    :func:`src.domain.near_dup.order_pair` orders them): a person's unstack beats the rule."""
    return [p for p in pairs if decisions.get(order_pair(*p)) != 'different']


def needing_a_vector(pairs: Sequence[Pair], facts: Mapping[int, Facts]) -> list[Pair]:
    """The pairs whose aspects disagree: only these are decided by the vector."""
    return [p for p in pairs if not same_aspect(facts[p[0]], facts[p[1]])]


def confirmed(
    pairs: Sequence[Pair],
    facts: Mapping[int, Facts],
    cosines: Mapping[Pair, float],
    cut: float,
) -> list[Pair]:
    """The pairs of equal aspect, and those of another aspect whose vector cosine is at or above ``cut``
    (a pair with no vector is not confirmed by one)."""
    undecided = set(needing_a_vector(pairs, facts))
    return [p for p in pairs if p not in undecided or cosines.get(p, -1.0) >= cut]


def unambiguous(pairs: Sequence[Pair]) -> Matched:
    """The pairs whose RAW has no other still and whose still has no other RAW. ``ambiguous`` counts the
    RAWs that had a candidate and are not matched."""
    stills_of: dict[int, set[int]] = {}
    raws_of: dict[int, set[int]] = {}
    for raw, still in pairs:
        stills_of.setdefault(raw, set()).add(still)
        raws_of.setdefault(still, set()).add(raw)
    matched = {
        raw: next(iter(stills))
        for raw, stills in stills_of.items()
        if len(stills) == 1 and len(raws_of[next(iter(stills))]) == 1
    }
    return Matched(matched, len(stills_of) - len(matched))


def resolve(
    facts: Mapping[int, Facts],
    photo_pairs: Iterable[tuple[int, int]],
    cosines: Mapping[Pair, float],
    decisions: Mapping[tuple[int, int], str],
    cut: float,
) -> Resolved:
    """The whole rule over the photo pairs that share a second: the tests in order, a person's broken pairs
    out, exactly one candidate on each side. ``cosines`` is keyed ``(raw, still)``; ``decisions`` are the
    live verdicts keyed as :func:`~src.domain.near_dup.order_pair` orders a pair."""
    candidates = without_broken(candidate_pairs(facts, photo_pairs), decisions)
    standing = confirmed(candidates, facts, cosines, cut)
    unique = unambiguous(standing)
    scored = {
        raw: (still, cosines[raw, still])
        for raw, still in unique.matched.items()
        if (raw, still) in cosines
    }
    return Resolved(scored, unique.ambiguous, len(unique.matched) - len(scored))
