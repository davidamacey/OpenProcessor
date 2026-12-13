"""Which photos a memory holds (``30_p2c_create.md`` section 4.4): chapters by the adaptive gap rule, a
quota per chapter that grows with the square root of its size, greedy maximal marginal relevance inside a
chapter, every important person at least once, and a cover whose faces lie inside the safe area.

Pure: a :class:`Shot` carries everything the choice reads. ``similarity`` is the larger of the frame
cosine, a time kernel (``exp(-dt / 10 min)``) and the Jaccard of the people sets, so two photos of one
moment never both make it unless nothing else is left.

Before the choice, :func:`thin_lookalikes` leaves one shot of each look-alike group: a hard rule (never two
photos of one memory at or above the cosine of the library's frame space, :func:`lookalike_cosine`). The
stack cut (0.98) removed none of the look-alikes inside a memory while 57 percent of the members had one at 0.90;
photos 3 s apart have a median frame cosine of 0.94, photos of one outing more than 30 minutes apart a median of
0.52. 0.80 on the PE frame space left no pair at or above it in any of 13 memories and still showed the judge
photos of one place in another framing at 0.72 to 0.80; the cut is now 0.72 (see :data:`LOOKALIKE_COSINE_BY_FRAME_SPACE`).
The number of shots that are left is the memory's count of distinct moments, which decides its length and whether
it is made at all. The look-alikes are not grouped by :mod:`src.domain.near_dup`: at this cut its connected
components chain across a whole outing, so a leader pass in quality order is used instead.
"""

from __future__ import annotations

import datetime as dt
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import numpy as np

from src.domain.framing import touches_edge
from src.domain.photo_look import NEUTRAL


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

Rect = tuple[float, float, float, float]

MIN_GAP: Final = dt.timedelta(minutes=30)

LOOKALIKE_COSINE_BY_FRAME_SPACE: Final[Mapping[str, float]] = MappingProxyType(
    {'pe_core_l14_336_v1': 0.72, 'mobileclip2_s2_v2': 0.765}
)
"""The frame cosine at or above which two photos of one memory are look-alikes, per frame space key.

PE: judged on the owner library (w31, 13 memories of 8 to 26 picks, every pair of picks). The 20 pairs the judge's
sheets show as look-alikes (same place and subject, other framing) lie at 0.716 to 0.797 (median 0.742); the other
2,634 pairs of the 13 memories have a 99th percentile of 0.76. A cut of 0.80 takes none of the 20; 0.72 takes 18
of the 20 and 1.9 percent of the other pairs, and leaves a pool of one outing about 25 percent fewer moments.
MobileCLIP2-S2: no judged sheets. Its scale is higher: on the 4,818 photos both encoders hold (one test project,
11.6 million pairs), the MobileCLIP2-S2 cut that picks the same number of pairs as PE at 0.72 is 0.764 (best F1
against the PE pairs 0.765). A start value to be judged when a library serves it."""


class LookalikeCutMissingError(LookupError):
    """The frame space has no measured look-alike cosine, so the thinning does not guess one (fail closed)."""


def lookalike_cosine(frame_space: str | None, override: float | None) -> float:
    """The look-alike cosine of a memory built from ``frame_space`` vectors: ``override`` (the profile's
    ``selection.lookalike_cosine``) when set, else the measured value of the space. No frame space (a library
    with no frame vectors) has nothing to compare: 0, which leaves the frames out of the thinning.

    Raises:
        LookalikeCutMissingError: the space has no entry in :data:`LOOKALIKE_COSINE_BY_FRAME_SPACE`.
    """
    if override is not None:
        return override
    if frame_space is None:
        return 0.0
    try:
        return LOOKALIKE_COSINE_BY_FRAME_SPACE[frame_space]
    except KeyError:
        msg = f'no look-alike cosine is measured for the frame space {frame_space!r}'
        raise LookalikeCutMissingError(msg) from None


OPEN_EYES_SLACK: Final = 0.10
"""An open-eyed shot stands in for a closed-eyed best one when its quality is within this share of it."""
GAP_FACTOR: Final = 3.0
SHORT_POOL: Final = 12
"""A pool shorter than this is one chapter."""
MIN_CHAPTER: Final = 4
MIN_CUT_CHAPTERS: Final = 2
TIME_SCALE_S: Final = 600.0
SAFE_AREA: Final[Rect] = (0.1, 0.1, 0.9, 0.9)
"""Faces of a cover lie inside this part of the picture, so a crop to another shape keeps them."""
LANDSCAPE_BONUS: Final = 1.15
LOOK_CLEAR: Final = NEUTRAL
"""A frame with nobody in it is a clear subject for a cover from this look score up (the zero-shot score is
0.5 where "good photo" and "bad photo" weigh the same)."""


@dataclass(frozen=True)
class Shot:
    """One eligible photo of a candidate. ``quality`` is its ``q`` (0 to 1) and ``sharpness`` the sharpness
    part of it (the stored measure against the blur limit, 0 to 1, 0.5 when never measured); ``weight`` is 1,
    or 0.2 when a show-less rule covers it; ``vector`` is a unit vector of the frame space, when it has one."""

    photo_key: int
    taken: dt.datetime
    quality: float
    weight: float = 1.0
    favourite: bool = False
    people: frozenset[int] = frozenset()
    landscape: bool = False
    faces: tuple[Rect, ...] = ()
    vector: np.ndarray | None = field(default=None, compare=False, hash=False)
    sharpness: float = 0.5
    look: float | None = None
    """The zero-shot look score (0 to 1), ``None`` while the library cannot compute it."""
    eyes_closed: bool = False
    """A main face of the photo has closed eyes. Set only when the library serves expressions and the profile's
    ``eyes_open_cover`` is on (:mod:`src.services.library.memories.shots`), so otherwise it is always ``False``."""


@dataclass(frozen=True)
class Reason:
    label: str
    value: str


@dataclass(frozen=True)
class Pick:
    shot: Shot
    chapter: int
    position: int
    role: str
    reasons: tuple[Reason, ...]


@dataclass(frozen=True)
class Selection:
    """The chosen photos by chapter, in time order, and the cover (also in ``picks``)."""

    picks: tuple[Pick, ...]
    chapters: int

    @property
    def cover(self) -> Pick:
        return next(p for p in self.picks if p.role == 'cover')


def drop_weak(pool: Sequence[Shot], share: float, share_with_face: float) -> list[Shot]:
    """``pool`` in time order without its weakest shots by look score: those in the lowest ``share`` of the
    shots that have a score, or the lowest ``share_with_face`` when the shot has a face (a photo of people is
    kept more readily). A shot with no look score is kept (nothing says it is weak), and fewer than two
    scored shots return the pool whole."""
    ordered = sorted(pool, key=lambda s: (s.taken, s.photo_key))
    scored = sorted((s for s in ordered if s.look is not None), key=lambda s: (s.look, s.photo_key))
    if len(scored) < 2:
        return ordered
    rank = {s.photo_key: i / (len(scored) - 1) for i, s in enumerate(scored)}
    return [
        s
        for s in ordered
        if s.photo_key not in rank or rank[s.photo_key] >= (share_with_face if s.faces else share)
    ]


def _merit(s: Shot) -> tuple[bool, float, float, int]:
    """The order a shot is kept in: a favourite, then quality (sharpness, how much the faces show, the
    pick), then sharpness, then the lower key."""
    return s.favourite, s.quality * s.weight, s.sharpness, -s.photo_key


def standout_pool(pool: Sequence[Shot], featured: frozenset[int], rest_share: float) -> list[Shot]:
    """The shots a month memory is chosen from, in time order: every shot of ``pool`` that is a ``featured``
    key (a photo of one of the month's standout events) and the best ``rest_share`` of the others (rounded
    up) by :func:`_merit`. A month chosen from all its photos holds the weak and the routine ones; the
    standout events are what the month is remembered for."""
    ordered = sorted(pool, key=lambda s: (s.taken, s.photo_key))
    rest = [s for s in ordered if s.photo_key not in featured]
    best = {
        s.photo_key
        for s in sorted(rest, key=_merit, reverse=True)[: math.ceil(rest_share * len(rest))]
    }
    return [s for s in ordered if s.photo_key in featured or s.photo_key in best]


def thin_lookalikes(pool: Sequence[Shot], cosine: float, burst_seconds: float = 0.0) -> list[Shot]:
    """``pool`` in time order with at most one shot of each distinct moment: the shots are taken best first
    (:func:`_merit`) and one is dropped when a kept shot has a frame cosine of at least ``cosine`` to it, or
    was taken within ``burst_seconds`` of it (a burst is one moment, whatever its frames look like), so
    no two kept shots are that alike or that close in time. A ``cosine`` of 0 or less leaves the frames out
    of it and a ``burst_seconds`` of 0 or less the clock; a shot with no frame vector is judged by the
    clock alone (the caller drops it first when it must be shown distinct)."""
    ordered = sorted(pool, key=lambda s: (s.taken, s.photo_key))
    if not ordered or (cosine <= 0 and burst_seconds <= 0):
        return ordered
    seconds = np.array([s.taken.timestamp() for s in ordered])
    dim = next((s.vector.shape[0] for s in ordered if s.vector is not None), 0)
    matrix = (
        np.stack([s.vector if s.vector is not None else np.zeros(dim, np.float32) for s in ordered])
        if dim
        else np.zeros((len(ordered), 0), np.float32)
    )
    kept: list[int] = []
    for i in sorted(range(len(ordered)), key=lambda i: _merit(ordered[i]), reverse=True):
        if kept and (
            (burst_seconds > 0 and float(np.abs(seconds[kept] - seconds[i]).min()) <= burst_seconds)
            or (
                cosine > 0
                and ordered[i].vector is not None
                and float((matrix[kept] @ matrix[i]).max()) >= cosine
            )
        ):
            continue
        kept.append(i)
    return [ordered[i] for i in sorted(kept)]


def memory_length(standard: int, per_extra_day: int, cap: int, moments: int, days: int) -> int:
    """Photos a memory holds: the ``standard`` length, more for a memory of several days (``per_extra_day``
    for each day after the first, at most ``cap``), never more than its distinct ``moments``."""
    wanted = standard if days <= 1 else min(cap, standard + per_extra_day * (days - 1))
    return min(wanted, moments)


def chapters_of(shots: Sequence[Shot], max_chapters: int) -> list[list[Shot]]:
    """Split by time at the largest gaps that are at least 30 minutes and three times the median gap, into
    at most ``max_chapters`` chapters of at least four photos; a short pool is one chapter."""
    ordered = sorted(shots, key=lambda s: (s.taken, s.photo_key))
    if len(ordered) < SHORT_POOL or max_chapters < MIN_CUT_CHAPTERS:
        return [ordered] if ordered else []
    gaps = [(b.taken - a.taken, i + 1) for i, (a, b) in enumerate(pairwise(ordered))]
    median = statistics.median(g.total_seconds() for g, _i in gaps)
    floor = max(MIN_GAP.total_seconds(), GAP_FACTOR * median)
    cuts: list[int] = []
    for gap, i in sorted(gaps, reverse=True):
        if gap.total_seconds() < floor or len(cuts) >= max_chapters - 1:
            break
        edges = sorted([0, *cuts, i, len(ordered)])
        if min(b - a for a, b in pairwise(edges)) >= MIN_CHAPTER:
            cuts.append(i)
    bounds = [0, *sorted(cuts), len(ordered)]
    return [ordered[a:b] for a, b in pairwise(bounds)]


def quotas(sizes: Sequence[int], total: int) -> list[int]:
    """Photos per chapter in proportion to the square root of its size (largest remainder), each chapter at
    least one and at most its size, the sum at most ``total``."""
    if not sizes or total <= 0:
        return [0] * len(sizes)
    total = min(total, sum(sizes))
    roots = [math.sqrt(n) for n in sizes]
    share = [total * r / sum(roots) for r in roots]
    out = [min(n, max(1, int(s))) for n, s in zip(sizes, share, strict=True)]
    order = sorted(range(len(sizes)), key=lambda i: share[i] - int(share[i]), reverse=True)
    while sum(out) < total:
        grown = False
        for i in order:
            if sum(out) < total and out[i] < sizes[i]:
                out[i] += 1
                grown = True
        if not grown:
            break
    while sum(out) > total:
        i = max(range(len(out)), key=lambda j: (out[j], sizes[j]))
        if out[i] <= 1:
            break
        out[i] -= 1
    return out


def _sim_to(chosen: Shot, pool: Sequence[Shot], matrix: np.ndarray | None) -> np.ndarray:
    """The similarity of every shot of ``pool`` to ``chosen``."""
    seconds = np.array([abs((s.taken - chosen.taken).total_seconds()) for s in pool])
    best = np.exp(-seconds / TIME_SCALE_S)
    if matrix is not None and chosen.vector is not None:
        best = np.maximum(best, matrix @ chosen.vector)
    if chosen.people:
        jac = np.array(
            [
                len(chosen.people & s.people) / len(chosen.people | s.people) if s.people else 0.0
                for s in pool
            ]
        )
        best = np.maximum(best, jac)
    return best


def mmr_pick(
    pool: Sequence[Shot],
    k: int,
    diversity: float,
    sharpness_weight: float = 0.0,
    edge_cut_weight: float = 0.0,
) -> list[Shot]:
    """Greedy maximal marginal relevance (Carbonell and Goldstein, 1998): repeatedly the shot with the
    highest ``(q + sharpness_weight * sharpness) * weight - edge_cut_weight * (a face of it runs to the
    photo's edge) - diversity * max similarity to the chosen``; favourites first of equal value. A weight
    above zero lets the sharper of two near-equal photos win, and the one whose face its own frame does not
    cut."""
    if k <= 0 or not pool:
        return []
    have = all(s.vector is not None for s in pool)
    matrix = np.stack([s.vector for s in pool if s.vector is not None]) if have else None
    value = np.array(
        [
            (s.quality + sharpness_weight * s.sharpness) * s.weight
            - (edge_cut_weight if any(touches_edge(f) for f in s.faces) else 0.0)
            + (0.01 if s.favourite else 0.0)
            for s in pool
        ]
    )
    worst = np.zeros(len(pool))
    left = np.ones(len(pool), dtype=bool)
    chosen: list[Shot] = []
    for _ in range(min(k, len(pool))):
        merit = np.where(left, value - diversity * worst, -np.inf)
        i = int(np.argmax(merit))
        chosen.append(pool[i])
        left[i] = False
        worst = np.maximum(worst, _sim_to(pool[i], pool, matrix))
    return chosen


def _inside(face: Rect) -> bool:
    return (
        face[0] >= SAFE_AREA[0]
        and face[1] >= SAFE_AREA[1]
        and face[2] <= SAFE_AREA[2]
        and face[3] <= SAFE_AREA[3]
    )


def prefer_open_eyes(
    shots: Sequence[Shot], key: Callable[[Shot], tuple[bool, float]]
) -> Sequence[Shot]:
    """``shots`` narrowed to the open-eyed ones of similar quality when the best by ``key`` (a favourite flag, then
    a quality) has closed eyes: those that are as much a favourite and within :data:`OPEN_EYES_SLACK` of its
    quality. Otherwise ``shots`` unchanged, so a clearly better photo or a favourite is never given up for a blink."""
    best = max(shots, key=key)
    if not best.eyes_closed:
        return shots
    favourite, quality = key(best)
    near = [
        s
        for s in shots
        if not s.eyes_closed
        and key(s)[0] == favourite
        and key(s)[1] >= quality * (1 - OPEN_EYES_SLACK)
    ]
    return near or shots


def can_cover(s: Shot) -> bool:
    """Whether ``s`` may be a memory's cover: it shows people, is a favourite, or is a clear subject (a
    look score of at least :data:`LOOK_CLEAR`; a library with no look scores has no evidence against it)."""
    return bool(s.faces) or s.favourite or s.look is None or s.look >= LOOK_CLEAR


def cover_of(chosen: Sequence[Shot], avoid: Collection[int] = frozenset()) -> Shot:
    """The cover: a photo that shows people or is a clear subject (a favourite, or a look score of at least
    :data:`LOOK_CLEAR`: never a hazy frame with nobody in it; a library with no look scores has no
    evidence against a frame), the favourite if there is one, else the best quality, landscape preferred,
    and the faces inside the safe area when any shot has them so. Photos of ``avoid`` (the covers of other
    memories) are left out while a clear one is left, so a photo covers one memory."""

    def rank(s: Shot) -> tuple[bool, float]:
        return s.favourite, s.quality * s.weight * (LANDSCAPE_BONUS if s.landscape else 1.0)

    shown = [s for s in chosen if can_cover(s)] or list(chosen)
    free = [s for s in shown if s.photo_key not in avoid] or shown
    safe = [s for s in free if all(_inside(f) for f in s.faces)]
    return max(prefer_open_eyes(safe or free, rank), key=rank)


def _cover_people(
    chosen: list[Shot], pool: Sequence[Shot], important: frozenset[int], k: int
) -> list[Shot]:
    """Swap in, for each important person the choice misses, their best shot in place of the weakest
    shot that is not the only one of another important person."""
    out = list(chosen)
    for person in sorted(important):
        if any(person in s.people for s in out):
            continue
        options = [s for s in pool if person in s.people and s not in out]
        if not options:
            continue
        best = max(options, key=lambda s: s.quality * s.weight)
        if len(out) < k:
            out.append(best)
            continue
        spare = [
            s
            for s in out
            if all(any(q in t.people for t in out if t is not s) for q in important & s.people)
        ]
        if spare:
            out.remove(min(spare, key=lambda s: s.quality * s.weight))
            out.append(best)
    return out


def select(
    pool: Sequence[Shot],
    *,
    total: int,
    diversity: float,
    max_chapters: int,
    important: frozenset[int] = frozenset(),
    sharpness_weight: float = 0.0,
    edge_cut_weight: float = 0.0,
    avoid_covers: Collection[int] = frozenset(),
) -> Selection:
    """Choose up to ``total`` shots of ``pool``: chapters, a quota each, MMR inside a chapter (leaning to
    sharp photos by ``sharpness_weight`` and away from a face the photo's own frame cuts by
    ``edge_cut_weight``), every important person with a shot in the pool at least once,
    then the cover (not one of ``avoid_covers``, the covers of other memories); each pick carries its reasons."""
    chapters = chapters_of(pool, max_chapters)
    sizes = [len(c) for c in chapters]
    per = quotas(sizes, total)
    chosen = [
        mmr_pick(c, q, diversity, sharpness_weight, edge_cut_weight)
        for c, q in zip(chapters, per, strict=True)
    ]
    flat = _cover_people([s for c in chosen for s in c], pool, important, total)
    where = {s.photo_key: i for i, c in enumerate(chapters) for s in c}
    by_chapter: defaultdict[int, list[Shot]] = defaultdict(list)
    for s in sorted(flat, key=lambda s: (s.taken, s.photo_key)):
        by_chapter[where[s.photo_key]].append(s)
    picks: list[Pick] = []
    cover = cover_of(flat, avoid_covers) if flat else None
    for chapter, (_idx, shots) in enumerate(sorted(by_chapter.items())):
        top = max(
            prefer_open_eyes(shots, lambda s: (False, s.quality * s.weight)),
            key=lambda s: s.quality * s.weight,
        )
        for position, s in enumerate(shots):
            picks.append(_pick(s, chapter, position, cover, top, important))
    return Selection(tuple(picks), len(by_chapter))


def _pick(
    s: Shot, chapter: int, position: int, cover: Shot | None, top: Shot, important: frozenset[int]
) -> Pick:
    reasons: list[Reason] = []
    if s.favourite:
        reasons.append(Reason('Favorite', 'you hearted it'))
    if s is top:
        reasons.append(Reason('Best of its part', 'the sharpest and clearest'))
    if s.people & important:
        reasons.append(Reason('People you care about', 'an important person is in it'))
    if not reasons:
        reasons.append(Reason('Different from the others', 'adds a new moment'))
    role = 'cover' if s is cover else ('key' if s.favourite or s is top else 'member')
    if role == 'cover':
        reasons.insert(0, Reason('Cover', 'a clear, well-framed photo'))
    return Pick(s, chapter, position, role, tuple(reasons))
