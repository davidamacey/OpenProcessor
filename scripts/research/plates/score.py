"""Metrics, tiers, intervals, splits and the no-plate-string guard of run R7.

Pure functions (offline unit tests in ``tests/research_scripts/test_plates.py``); the run's driver is
``evaluate.py``. Intervals: Wilson and Clopper-Pearson from ``scipy.stats.binomtest(...).proportion_ci``
(https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html), the paired bootstrap is
10,000 resamples by plate or group.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import binomtest


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SEED = 20261104
BOOTSTRAP_RESAMPLES = 10_000
TIER_CONFIDENT = 'confident'
TIER_PARTIAL = 'partial'
TIER_NONE = 'none'
# O/I/B/S/Z fold to the digit they are mistaken for; the values are not keys, so folding twice changes nothing.
CONFUSABLES: Mapping[str, str] = {'O': '0', 'I': '1', 'B': '8', 'S': '5', 'Z': '2'}
MIN_GROUP = 3
MIN_GROUPS_MEASURED = 30
# Set P reference check (registered): the share of the public crops the reference keeps and its exact match.
REFERENCE_MIN_KEPT_SHARE = 0.80
REFERENCE_MIN_EXACT = 0.97
# The 0.99 lower bound needs 368 clean confident readings; at 30% coverage that is 1,227 agreed boxes.
TIER_MIN_CLEAN_CONFIDENT = 368
TIER_MIN_COVERAGE = 0.30
TIER_MIN_BOXES = math.ceil(TIER_MIN_CLEAN_CONFIDENT / TIER_MIN_COVERAGE)
BURST_MIN_FRAMES = 3
# A string that may sit in a score file: an identifier (reader, set, tier names). A plate is upper case.
_SAFE_STRING = re.compile(r'^[a-z][a-z0-9_.\-/ ]*$')


def run_output_root() -> Path:
    """``artifacts_local/research/R7`` of the main checkout (a worktree lives inside it, under ``.claude/worktrees``)."""
    here = Path(__file__).resolve()
    # from a worktree the search starts at the main checkout: the worktree may hold a stray artifacts_local of its own
    trees = (parent for parent in here.parents if parent.parts[-3:-1] == ('.claude', 'worktrees'))
    start = next((tree.parents[2] for tree in trees), here.parent)
    for parent in (start, *start.parents):
        if (parent / 'artifacts_local').is_dir():
            return parent / 'artifacts_local' / 'research' / 'R7'
    raise FileNotFoundError('no artifacts_local folder above this checkout: refused')


def edit_distance(a: str, b: str) -> int:
    return int(Levenshtein.distance(a, b))


def char_accuracy(pairs: Sequence[tuple[str, str]]) -> float:
    """1 - CER over (reading, truth) pairs: summed edit distance over summed truth length."""
    total = sum(len(t) for _, t in pairs)
    if total == 0:
        raise ValueError('no truth characters')
    return 1.0 - sum(edit_distance(p, t) for p, t in pairs) / total


def fold(text: str) -> str:
    return ''.join(CONFUSABLES.get(ch, ch) for ch in text)


def exact(pred: str, truth: str, *, folded: bool = False) -> bool:
    return (fold(pred) == fold(truth)) if folded else pred == truth


def assign_tier(text: str, conf: float | None, c_hi: float) -> str:
    """``none`` for no text, ``confident`` at or above the cut, else ``partial``; no confidence is partial."""
    if not text:
        return TIER_NONE
    if conf is not None and conf >= c_hi:
        return TIER_CONFIDENT
    return TIER_PARTIAL


def wilson(k: int, n: int) -> tuple[float, float]:
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method='wilson')
    return float(ci.low), float(ci.high)


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method='exact')
    return float(ci.low), float(ci.high)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p of the discordant pairs (a right and b wrong, a wrong and b right)."""
    n = only_a + only_b
    return 1.0 if n == 0 else float(binomtest(min(only_a, only_b), n, 0.5).pvalue)


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    clusters: Sequence[str] | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Mean of ``a - b`` and its 95% interval; items resample whole when ``clusters`` names a group each."""
    if len(a) != len(b) or not a:
        raise ValueError('paired samples of one length, not empty')
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
        means = diff[idx].mean(axis=1)
    else:
        names = sorted(set(clusters))
        sums = np.array([diff[[i for i, c in enumerate(clusters) if c == n]].sum() for n in names])
        sizes = np.array([sum(1 for c in clusters if c == n) for n in names], float)
        pick = rng.integers(0, len(names), size=(resamples, len(names)))
        means = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


@dataclass(frozen=True)
class RiskPoint:
    threshold: float
    coverage: float
    n_kept: int
    n_correct: int

    @property
    def precision(self) -> float:
        return self.n_correct / self.n_kept if self.n_kept else float('nan')


def risk_coverage(items: Sequence[tuple[float, bool]]) -> list[RiskPoint]:
    """One point per distinct confidence, from the highest: what is kept at or above it and how right it is."""
    if not items:
        return []
    ordered = sorted(items, key=lambda it: -it[0])
    points: list[RiskPoint] = []
    correct = 0
    for i, (conf, ok) in enumerate(ordered):
        kept = i + 1
        correct += int(ok)
        if i + 1 == len(ordered) or ordered[i + 1][0] != conf:
            points.append(RiskPoint(conf, kept / len(ordered), kept, correct))
    return points


def fit_cut(dev_items: Sequence[tuple[float, bool]], target_precision: float) -> float | None:
    """The lowest confidence whose dev precision is at least the target (most coverage); ``None`` if none."""
    ok = [p for p in risk_coverage(dev_items) if p.precision >= target_precision]
    return min(p.threshold for p in ok) if ok else None


def split_dev_test(ids_by_group: Mapping[str, Sequence[str]], seed: int = SEED) -> dict[str, str]:
    """``id -> 'dev' | 'test'``: inside each group a seeded shuffle of the sorted ids, then alternate."""
    out: dict[str, str] = {}
    for group in sorted(ids_by_group):
        ids = sorted(ids_by_group[group])
        random.Random(f'{seed}:{group}').shuffle(ids)
        for i, item in enumerate(ids):
            out[item] = 'dev' if i % 2 == 0 else 'test'
    return out


def same_plate_groups(
    settled: Mapping[str, str], min_size: int = MIN_GROUP
) -> dict[str, list[str]]:
    """Photos by equal settled text; only groups of at least ``min_size`` photos (a group of 2 is not counted)."""
    by_text: dict[str, list[str]] = {}
    for photo, text in settled.items():
        if text:
            by_text.setdefault(text, []).append(photo)
    return {t: sorted(p) for t, p in by_text.items() if len(p) >= min_size}


def vote_measurable(n_groups: int, threshold: int = MIN_GROUPS_MEASURED) -> bool:
    return n_groups >= threshold


def reference_check(n_public: int, n_kept: int, n_exact: int) -> dict[str, Any]:
    """Rule 1 of the set P amendment: the reference keeps at least 80% of the public crops and its
    agreed texts match the human texts at least 0.97. ``used`` is false when either fails."""
    kept_share = n_kept / n_public if n_public else 0.0
    exact = n_exact / n_kept if n_kept else 0.0
    return {
        'n_public': n_public,
        'n_kept': n_kept,
        'n_exact': n_exact,
        'kept_share': kept_share,
        'exact': exact,
        'used': n_kept > 0
        and kept_share >= REFERENCE_MIN_KEPT_SHARE
        and exact >= REFERENCE_MIN_EXACT,
    }


def tier_status(n_boxes: int, bar_met: bool) -> str:
    """``not_shown`` when the part has fewer agreed boxes than the registered arithmetic needs."""
    if n_boxes < TIER_MIN_BOXES:
        return 'not_shown'
    return 'met' if bar_met else 'missed'


def agreement_count(a: Sequence[str], b: Sequence[str]) -> int:
    """Boxes where two readers give the same non-empty text (an empty pair does not agree)."""
    return sum(1 for x, y in zip(a, b, strict=True) if x and x == y)


def all_agree_count(readings: Sequence[Sequence[str]]) -> int:
    """Boxes where every reader gives the same non-empty text."""
    return sum(1 for texts in zip(*readings, strict=True) if texts[0] and len(set(texts)) == 1)


def burst_consistency(windows: Sequence[Sequence[str]]) -> dict[str, Any]:
    """Per window (one reading per frame; at least 3 frames are used): the share of frames equal to the
    most common non-empty reading (an empty frame counts against), and whether all frames agree."""
    shares: list[float] = []
    agree = 0
    for frames in windows:
        if len(frames) < BURST_MIN_FRAMES:
            continue
        counts: dict[str, int] = {}
        for text in frames:
            if text:
                counts[text] = counts.get(text, 0) + 1
        top = max(counts.values(), default=0)
        shares.append(top / len(frames))
        agree += int(top == len(frames))
    return {
        'n_windows': len(shares),
        'mean_share': sum(shares) / len(shares) if shares else float('nan'),
        'all_agree_share': agree / len(shares) if shares else float('nan'),
    }


def assert_no_plate_strings(obj: Any, _path: str = '$') -> None:
    """Refuse an aggregate that holds a string which could be a plate (anything but a lower-case identifier)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_plate_strings(v, f'{_path}.{k}')
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_plate_strings(v, f'{_path}[{i}]')
    elif isinstance(obj, str) and not _SAFE_STRING.match(obj):
        raise ValueError(
            f'a string value at {_path} is not an identifier: refused (no plate text in a score file)'
        )


def ensure_output_path(path: Path, root: Path | None = None) -> Path:
    root = root or run_output_root()
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f'output {path} is outside {root}: refused')
    return resolved


def write_aggregates(path: Path, obj: Mapping[str, Any], root: Path | None = None) -> None:
    """Write a score file (numbers and identifiers only) under the run's output folder."""
    assert_no_plate_strings(obj)
    target = ensure_output_path(path, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
