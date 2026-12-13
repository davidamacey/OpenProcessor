"""Which memories to offer, and how good a photo is for one (``30_p2c_create.md`` sections 4.3 and 4.4).

``S = w1*log(n) + w2*importance + w3*novelty + w4*occasion + w5*quality_top_k + w6*anniversary
- w7*recently_shown - show_less_penalty``: the weighted sum of the named terms of :func:`terms_of`, which the
build stores with each memory (``memory_details.score_terms``) so a later ranking can learn from what the
person saved and dismissed. Pure: the numbers come from the ``memories_profile`` and the facts of a
candidate; nothing here reads a database.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.quality_signals import DEFAULT_BLUR_MAX


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

NAMED_BOOST: Final = 1.5
WITH_ME_BOOST: Final = 1.5
TOP_K: Final = 10
FACE_AREA_GAIN: Final = 4.0
"""A face covering a quarter of the photo is fully prominent."""
SHARP_SPAN: Final = 4.0
"""Sharpness at this many times the blur limit counts as fully sharp: 240 at the default limit of 60 on the
1024 px scale, a point that 94 in 100 real photos reach, as 120 (4 x 30) was on the 2048 px scale
(``docs/research/sharpness_thresholds.md``)."""
UNMEASURED: Final = 0.5
CLIPPED_COST: Final = 0.5
UNSET_BLUR_LIMIT: Final = DEFAULT_BLUR_MAX


@dataclass(frozen=True)
class Weights:
    """``w1`` to ``w7``, the fields of ``memories_profile.weights``."""

    size: float
    people: float
    novelty: float
    occasion: float
    quality: float
    anniversary: float
    recently_shown: float


@dataclass(frozen=True)
class Person:
    """A person present in a candidate: how many photos the library holds of them, whether the person
    named them, and whether they are often with the library's owner."""

    photo_count: int
    named: bool
    with_me: bool = False


@dataclass(frozen=True)
class Candidate:
    """The facts a score is made of."""

    n_eligible: int
    people: Sequence[Person] = ()
    novelty: float = 0.0
    occasion: float = 0.0
    top_quality: Sequence[float] = ()
    years_ago: int | None = None
    days_since_seen: float | None = None
    n_dismissed_of_kind: int = 0
    show_less_penalty: float = 0.0


def importance(people: Iterable[Person]) -> float:
    """The sum over present persons of ``log(1 + photo_count)``, times 1.5 when named and again 1.5 when
    often with the owner."""
    total = 0.0
    for p in people:
        gain = math.log1p(max(p.photo_count, 0))
        gain *= NAMED_BOOST if p.named else 1.0
        gain *= WITH_ME_BOOST if p.with_me else 1.0
        total += gain
    return total


def quality_top_k(qualities: Iterable[float], k: int = TOP_K) -> float:
    """The mean quality of the best ``k`` photos (0 for none)."""
    best = sorted(qualities, reverse=True)[:k]
    return sum(best) / len(best) if best else 0.0


def anniversary(years_ago: int | None, years: Sequence[int]) -> float:
    """1 for a memory ``years_ago`` back when that is one of ``years`` (``lifecycle.anniversary_years`` of
    the profile), else 0."""
    return 1.0 if years_ago is not None and years_ago in years else 0.0


def recently_shown(days_since_seen: float | None, dismissed: int, window_days: float) -> float:
    """A penalty that is 1 just after a memory was seen and fades to 0 over ``window_days``, plus 0.5 for
    each dismissed memory of the same kind (at most 2 in all)."""
    seen = 0.0 if days_since_seen is None else max(0.0, 1.0 - days_since_seen / window_days)
    return min(2.0, seen + 0.5 * max(dismissed, 0))


GAINS: Final = ('size', 'people', 'novelty', 'occasion', 'quality', 'anniversary')
"""The terms that raise ``S``, each times its weight of the same name."""


def terms_of(
    c: Candidate, *, shown_days: float, anniversary_years: Sequence[int]
) -> dict[str, float]:
    """The named terms of the score ``S`` of a candidate, before the weights; not defined for a
    candidate with no eligible photo."""
    if c.n_eligible < 1:
        msg = 'a candidate with no eligible photo has no score'
        raise ValueError(msg)
    return {
        'size': math.log(c.n_eligible),
        'people': importance(c.people),
        'novelty': c.novelty,
        'occasion': c.occasion,
        'quality': quality_top_k(c.top_quality),
        'anniversary': anniversary(c.years_ago, anniversary_years),
        'recently_shown': recently_shown(c.days_since_seen, c.n_dismissed_of_kind, shown_days),
        'show_less': c.show_less_penalty,
    }


def weighed(terms: Mapping[str, float], w: Weights) -> float:
    """``S`` from its terms: the weighted gains, less ``w7`` times the fade, less the show-less penalty."""
    gains: float = sum(getattr(w, name) * terms[name] for name in GAINS)
    return gains - w.recently_shown * terms['recently_shown'] - terms['show_less']


def score(
    c: Candidate, w: Weights, *, shown_days: float, anniversary_years: Sequence[int]
) -> float:
    """The score ``S`` of a candidate: :func:`weighed` over :func:`terms_of`."""
    return weighed(terms_of(c, shown_days=shown_days, anniversary_years=anniversary_years), w)


@dataclass(frozen=True)
class Offer:
    """A scored candidate ready to be offered: its kind, score and photo set."""

    key: str
    kind: str
    score: float
    photos: frozenset[int]


def overlap(a: frozenset[int], b: frozenset[int]) -> float:
    """The share of the smaller set that lies in the other."""
    small = min(len(a), len(b))
    return len(a & b) / small if small else 0.0


def pick_offers(
    offers: Iterable[Offer],
    kept: Sequence[frozenset[int]],
    *,
    limit: int,
    max_overlap: float,
) -> list[Offer]:
    """At most ``limit`` offers, best score first, at most one per kind, none sharing more than
    ``max_overlap`` of its photos with a memory in ``kept`` (saved or recently shown) or with an offer
    already picked."""
    chosen: list[Offer] = []
    taken = list(kept)
    kinds: set[str] = set()
    for offer in sorted(offers, key=lambda o: (-o.score, o.key)):
        if len(chosen) >= limit:
            break
        if offer.kind in kinds or any(overlap(offer.photos, t) > max_overlap for t in taken):
            continue
        chosen.append(offer)
        kinds.add(offer.kind)
        taken.append(offer.photos)
    return chosen


def sharpness_quality(
    sharpness: float | None, blur_limit: float | None, clipped: float | None
) -> float:
    """0 to 1 from the whole-photo sharpness against the library's blur limit, less the clipped share
    of pixels; a photo whose sharpness was never measured is 0.5."""
    if sharpness is None:
        return UNMEASURED
    limit = blur_limit if blur_limit else UNSET_BLUR_LIMIT
    sharp = min(1.0, max(0.0, sharpness) / (SHARP_SPAN * limit))
    return max(0.0, sharp - CLIPPED_COST * min(1.0, max(0.0, clipped or 0.0)))


def prominence(face_area: float, importance_share: float) -> float:
    """How much the photo's subject shows: the faces' area fraction, weighted by the importance (0 to 1)
    of the people in it; 0 with no face."""
    area = min(1.0, FACE_AREA_GAIN * max(face_area, 0.0))
    return area * (0.5 + 0.5 * min(1.0, max(importance_share, 0.0)))


@dataclass(frozen=True)
class QualityWeights:
    """``q = a*sharpness + b*prominence + c*favourite + d*pick + e*look + f*smile``, divided by the sum of the
    weights. ``smile`` is 0 until smiles are measured on real photos; the profile's ``quality_smile`` sets it."""

    sharpness: float
    prominence: float
    favourite: float
    pick: float
    look: float = 0.0
    smile: float = 0.0


def photo_quality(
    sharp: float,
    prom: float,
    *,
    favourite: bool,
    picked: bool,
    w: QualityWeights,
    look: float = 0.5,
    smile: float = 0.0,
) -> float:
    """The quality ``q`` of one photo, 0 to 1 (``look`` is the zero-shot look score, 0.5 when unknown; ``smile`` the
    share of its judged main faces that smile, 0 with faces off or not judged)."""
    total = w.sharpness + w.prominence + w.favourite + w.pick + w.look + w.smile
    if total <= 0:
        return 0.0
    raw = (
        w.sharpness * sharp
        + w.prominence * prom
        + w.favourite * favourite
        + w.pick * picked
        + w.look * look
        + w.smile * smile
    )
    return raw / total
