"""The threshold rule for the utility meanings, as pure functions (the tool is ``library_eval_utility.py``).

* the photos are split by photo, seeded, into a tuning half and a held-out half (``eval_split.split_groups``,
  each stratum halved): phrases are judged on the tuning half, the numbers that are reported come from the
  held-out half;
* the threshold is the repo's rule (``scripts/research/title_model/score.py:pick_threshold``, also lane
  L-C7b's rule for R8): the lowest cosine at which the photos scoring at or above it have a precision of
  at least ``PRECISION``;
* every rate carries a two-sided Wilson 95 % interval (``_eval_stats.wilson``: scipy
  ``binomtest(...).proportion_ci(method='wilson')``, the score interval of Wilson 1927, see
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

A meaning's score for a photo is the best cosine of its phrases. A photo with no entry in the score map is
below the search floor (the route does not serve it) and never counts as a hit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.bench import eval_split
from scripts.bench._eval_stats import wilson
from scripts.research.title_model.score import pick_threshold


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

UTILITY_CLASSES = ('screenshot', 'document', 'receipt', 'whiteboard')
PRECISION = 0.90
SEED = 20261117  # the seed of plan R9
DEPTH_EPSILON = 1e-9


@dataclass(frozen=True)
class Photo:
    """One photo of the test library: its wire id, its path in its set, the set, its utility classes (none: negative)."""

    image_id: str
    file: str
    set: str
    classes: frozenset[str]


def split_photos(photos: Iterable[Photo], seed: int = SEED) -> tuple[set[str], set[str]]:
    """``(tuning, held-out)`` image ids; each stratum (set and first class) is halved, the odd photo goes to held-out."""
    strata = {p.image_id: f'{p.set}:{min(p.classes) if p.classes else ""}' for p in photos}
    tuning, held = eval_split.split_groups(strata, seed, strata)
    return set(tuning), set(held)


def depth_floor(phrases: Iterable[str], cuts: Mapping[str, float]) -> float | None:
    """The lowest cosine every phrase answered completely: the highest cut score of ``phrases`` (``None``: none cut).

    A phrase whose search list stopped at the depth bound hides every score below its lowest served one.
    """
    found = [cuts[p] for p in phrases if p in cuts]
    return max(found) if found else None


def best_scores(
    phrase_scores: Mapping[str, Mapping[str, float]],
    phrases: Sequence[str],
    cuts: Mapping[str, float],
) -> dict[str, float]:
    """Per photo the best cosine of ``phrases``; scores below the depth floor are dropped (they may hide a higher one)."""
    best: dict[str, float] = {}
    for phrase in phrases:
        for image_id, score in phrase_scores[phrase].items():
            if score > best.get(image_id, float('-inf')):
                best[image_id] = score
    floor = depth_floor(phrases, cuts)
    if floor is None:
        return best
    return {i: s for i, s in best.items() if s >= floor}


def fit_threshold(
    scores: Mapping[str, float], ids: Collection[str], positives: Collection[str]
) -> float | None:
    """The lowest cosine whose hits among ``ids`` have precision >= ``PRECISION``; ``None`` when none does."""
    served = [i for i in sorted(ids) if i in scores]
    return pick_threshold([scores[i] for i in served], [i in positives for i in served], PRECISION)


def _rate(k: int, n: int) -> dict[str, Any]:
    low, high = wilson(k, n)
    return {'k': k, 'n': n, 'rate': k / n if n else None, 'low95': low, 'high95': high}


def measure(
    scores: Mapping[str, float],
    ids: Collection[str],
    positives: Collection[str],
    threshold: float | None,
    *,
    per_class: Mapping[str, Collection[str]] | None = None,
    extra_positives: Collection[str] | None = None,
) -> dict[str, Any]:
    """Recall and precision of the photos at or above ``threshold`` among ``ids``, with Wilson bounds.

    ``per_class`` adds the recall of each class at the same threshold; ``extra_positives`` adds the
    precision against a wider truth (a hit on any utility photo).
    """
    pos = {i for i in ids if i in positives}
    block: dict[str, Any] = {
        'threshold': threshold,
        'n_positive': len(pos),
        'n_negative': len(ids) - len(pos),
        'hits': None,
        'recall': None,
        'precision': None,
        'at_depth_bound': False,
    }
    if threshold is None:
        return block
    hits = {i for i in ids if i in scores and scores[i] >= threshold}
    true_hits = hits & pos
    block['hits'] = len(hits)
    block['recall'] = _rate(len(true_hits), len(pos))
    block['precision'] = _rate(len(true_hits), len(hits))
    if extra_positives is not None:
        block['precision_any_utility'] = _rate(
            len(hits & {i for i in ids if i in extra_positives}), len(hits)
        )
    if per_class is not None:
        block['per_class_recall'] = {
            name: _rate(
                len(hits & {i for i in ids if i in members}),
                len({i for i in ids if i in members}),
            )
            for name, members in per_class.items()
        }
    return block


def fit_report(
    scores: Mapping[str, float],
    positives: Collection[str],
    tuning: Collection[str],
    held: Collection[str],
    valid_from: float | None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Threshold and numbers of the tuning half, of the held-out half, and of the tuning threshold on the held-out half.

    ``heldout`` is fitted and measured on the held-out half (the numbers the report quotes); the tuning
    threshold applied to it (``heldout_at_tuning_threshold``) is the out-of-sample check of that number.
    ``valid_from`` is the depth floor: a threshold at or below it may hide a lower true one (``at_depth_bound``).
    """
    t_tune = fit_threshold(scores, tuning, positives)
    t_held = fit_threshold(scores, held, positives)
    report = {
        'tuning': measure(scores, tuning, positives, t_tune, **kwargs),
        'heldout': measure(scores, held, positives, t_held, **kwargs),
        'heldout_at_tuning_threshold': measure(scores, held, positives, t_tune, **kwargs),
    }
    if valid_from is not None:
        for block in report.values():
            t = block['threshold']
            block['at_depth_bound'] = t is not None and t <= valid_from + DEPTH_EPSILON
    return report


def phrase_contributions(
    phrase_scores: Mapping[str, Mapping[str, float]],
    phrases: Sequence[str],
    positives: Collection[str],
    ids: Collection[str],
    threshold: float,
) -> list[dict[str, Any]]:
    """Per phrase on ``ids`` at ``threshold``: its true hits, the true hits only it brings, its false hits."""
    hit_sets = {
        p: {i for i in ids if phrase_scores[p].get(i, float('-inf')) >= threshold} for p in phrases
    }
    rows = []
    for p in phrases:
        true_hits = hit_sets[p] & set(positives)
        others = set().union(*(hit_sets[q] for q in phrases if q != p))
        rows.append(
            {
                'phrase': p,
                'true_hits': len(true_hits),
                'unique_true_hits': len(true_hits - others),
                'false_hits': len(hit_sets[p] - set(positives)),
            }
        )
    return rows
