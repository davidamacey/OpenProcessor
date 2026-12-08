"""Run R5: the tiered picker, the split by group id and the pick-accuracy statistics.

Tiers in order: a flagged utility photo or duplicate loser is last; sharpness and exposure; faces;
one head (aesthetic or phrase pair) as the last tie-break. Pure functions, no model, no file.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

TAUS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
N_SPLITS = 5
BOOTSTRAP_RESAMPLES = 10_000


@dataclass(frozen=True)
class Photo:
    """The signals of one photo; a later tier reads only the fields its arm names."""

    key: str
    lap_var: float
    exposure_bad: bool = False
    utility: bool = False
    duplicate_loser: bool = False
    n_frontal: int = 0
    largest_face: float = 0.0
    n_closed: int = 0
    n_smiling: int = 0
    aesthetic: float = 0.0
    pair: float = 0.0


@dataclass(frozen=True)
class Arm:
    name: str
    exposure: bool = False
    faces: bool = False
    eyes: bool = False
    head: str | None = None  # 'aesthetic', 'pair' or None


ARMS = (
    Arm('S'),
    Arm('T1', exposure=True),
    Arm('T2', exposure=True, faces=True),
    Arm('T2+H', exposure=True, faces=True, head='aesthetic'),
    Arm('T2+P', exposure=True, faces=True, head='pair'),
    Arm('T2+E', exposure=True, faces=True, eyes=True),
)


def _argmax(indices: Sequence[int], values: Sequence[float]) -> int:
    return max(indices, key=lambda i: (values[i], -i))


def _keep_best(indices: Sequence[int], keys: Sequence[tuple[float, ...]]) -> list[int]:
    top = max(keys[i] for i in indices)
    return [i for i in indices if keys[i] == top]


def _face_key(p: Photo, arm: Arm) -> tuple[float, ...]:
    eyes = (-p.n_closed, p.n_smiling) if arm.eyes else ()
    return (*eyes, p.n_frontal, p.largest_face)


def _pick_one(photos: Sequence[Photo], remaining: Sequence[int], arm: Arm, tau: float) -> int:
    lap = [p.lap_var for p in photos]
    if arm.name == 'S':
        return _argmax(remaining, lap)
    pool = [i for i in remaining if not (photos[i].utility or photos[i].duplicate_loser)]
    if not pool:
        return _argmax(remaining, lap)
    if arm.exposure:
        pool = [i for i in pool if not photos[i].exposure_bad] or pool
    sharp = [math.log1p(v) for v in lap]
    best = max(sharp[i] for i in pool)
    pool = [i for i in pool if sharp[i] >= best - tau]
    if arm.faces:
        pool = _keep_best(pool, [_face_key(p, arm) for p in photos])
    if arm.head == 'aesthetic':
        pool = _keep_best(pool, [(p.aesthetic,) for p in photos])
    elif arm.head == 'pair':
        pool = _keep_best(pool, [(p.pair,) for p in photos])
    return _argmax(pool, lap)


def pick(photos: Sequence[Photo], arm: Arm, tau: float = 0.0) -> int:
    return _pick_one(photos, list(range(len(photos))), arm, tau)


def split_ids(ids: Sequence[str], seed: int) -> tuple[list[str], list[str]]:
    """The fit half and the scoring half of the sorted ids; the same seed gives the same split."""
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    cut = len(shuffled) // 2
    return sorted(shuffled[:cut]), sorted(shuffled[cut:])


def correct_picks(
    groups: Mapping[str, Sequence[Photo]],
    truth: Mapping[str, int],
    ids: Sequence[str],
    arm: Arm,
    tau: float,
) -> list[bool]:
    """For each id in order: did the arm pick the judge's best photo (index in the group)."""
    return [pick(groups[g], arm, tau) == truth[g] for g in ids]


def pick_accuracy(correct: Sequence[bool]) -> float:
    return sum(correct) / len(correct) if correct else float('nan')


def fit_tau(
    groups: Mapping[str, Sequence[Photo]], truth: Mapping[str, int], ids: Sequence[str], arm: Arm
) -> float:
    """The band with the best accuracy on the fit ids; the smaller band on a tie."""
    if arm.name == 'S':
        return 0.0
    scored = [(pick_accuracy(correct_picks(groups, truth, ids, arm, t)), -t) for t in TAUS]
    return -max(scored)[1]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a rate."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, seed: int = 0, resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[float, float, float]:
    """Mean of (b - a) over groups and its 95% interval from resampling groups with replacement."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def spread(values: Sequence[float]) -> float:
    """Sample standard deviation over the splits."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def beats(a_per_split: Sequence[float], b_per_split: Sequence[float]) -> tuple[float, float, bool]:
    """The bar: arm B beats arm A when the mean gain over the splits exceeds the larger spread."""
    gain = float(np.mean(b_per_split) - np.mean(a_per_split))
    sd = max(spread(a_per_split), spread(b_per_split))
    return gain, sd, gain > sd
