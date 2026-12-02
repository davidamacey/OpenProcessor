"""The threshold rule for the utility meanings, as pure functions (the tool is ``library_eval_utility.py``).

* the photos are split by photo, seeded, into a tuning half and a held-out half (``eval_split.split_groups``,
  each stratum halved): phrases are judged on the tuning half, the numbers that are reported come from the
  held-out half;
* the threshold is the repo's rule (``scripts/research/title_model/score.py:pick_threshold``, also lane
  L-C7b's rule for R8): the lowest cosine at which the photos scoring at or above it have a precision of
  at least ``PRECISION``; it decides which photos a utility meaning SHOWS;
* the keep-out limit is a second operating point on the same scores, for the one decision whose costs are
  uneven: keeping a photo out of a created output (a memory loses an ordinary photo: cheap; a memory shows
  a screenshot: the product is wrong). It is the highest cosine whose hits still hold ``RECALL`` of the
  utility photos, read off ``sklearn.metrics.precision_recall_curve`` (element ``i`` of ``recall`` is the
  recall of the scores ``>= thresholds[i]``), the constrained operating point of scikit-learn's user guide
  section 3.3, "Tuning the decision threshold for class prediction"
  (https://scikit-learn.org/stable/modules/classification_threshold.html); its cost is the share of
  negative photos at or above it (``negatives_at_or_above``);
* the product's band is per meaning and may carry a text gate (``Limits.keep_out_text_min``): a photo is
  kept out when it is at or above a meaning's photo threshold (a member) or at or above that meaning's band
  limit, except a band photo whose text was read and covers less than the gate. ``fit_band_limits`` fits the
  limits greedily on the tuning half (the one that adds the most utility photos per ordinary photo is
  lowered, one ``BAND_STEP`` at a time, until the union recall reaches the target; no limit is ever raised
  above its photo threshold) and ``kept_out_ids`` applies them; a photo with no text area on record was
  not read and keeps the band (fail closed);
* every rate carries a two-sided Wilson 95 % interval (``_eval_stats.wilson``: scipy
  ``binomtest(...).proportion_ci(method='wilson')``, the score interval of Wilson 1927, see
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

A meaning's score for a photo is the best cosine of its phrases. A photo with no entry in the score map is
below the search floor (the route does not serve it) and never counts as a hit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.metrics import precision_recall_curve

from scripts.bench import eval_split
from scripts.bench._eval_stats import wilson
from scripts.research.title_model.score import pick_threshold


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

UTILITY_CLASSES = ('screenshot', 'document', 'receipt', 'whiteboard')
PRECISION = 0.90
RECALL = 0.98
"""The keep-out target: the share of the utility photos a created output must keep out."""
UNSERVED = -2.0  # below every cosine: a photo the search does not serve (below its floor)
BAND_STEP = 0.0005
"""The cosine step of ``fit_band_limits``."""
RECALL_EPSILON = 1e-12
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


def fit_recall_threshold(
    scores: Mapping[str, float],
    ids: Collection[str],
    positives: Collection[str],
    target: float = RECALL,
    *,
    floor: float | None = UNSERVED,
) -> float | None:
    """The highest cosine whose hits among ``ids`` hold at least ``target`` of the positives among them.

    A photo of ``ids`` with no score is below the search floor: it can only be reached by a limit under
    every served cosine, which this measurement cannot place, so ``None`` (as with no positive at all).
    ``floor=None`` is for scores that are not cosines (a probe's decision values): every photo of ``ids``
    must be scored and no cut is refused for lying low.
    """
    ordered = sorted(ids)
    truth = np.array([i in positives for i in ordered], dtype=bool)
    if not truth.any():
        return None
    values = np.array(
        [scores[i] if floor is None else scores.get(i, floor) for i in ordered], dtype=np.float64
    )
    _, recall, thresholds = precision_recall_curve(truth, values)
    holding = np.flatnonzero(recall[:-1] >= target - RECALL_EPSILON)
    limit = float(thresholds[holding[-1]])
    return None if floor is not None and limit <= floor else limit


def rate(k: int, n: int) -> dict[str, Any]:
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
    block['recall'] = rate(len(true_hits), len(pos))
    block['precision'] = rate(len(true_hits), len(hits))
    block['negatives_at_or_above'] = rate(len(hits - pos), len(ids) - len(pos))
    if extra_positives is not None:
        block['precision_any_utility'] = rate(
            len(hits & {i for i in ids if i in extra_positives}), len(hits)
        )
    if per_class is not None:
        block['per_class_recall'] = {
            name: rate(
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


def keep_out_report(
    scores: Mapping[str, float],
    positives: Collection[str],
    tuning: Collection[str],
    held: Collection[str],
    target: float = RECALL,
    **kwargs: Any,
) -> dict[str, Any]:
    """The keep-out limit fitted on the tuning half at ``target`` and measured on the held-out half.

    ``heldout_at_tuning_threshold`` is the number to quote (recall, its Wilson bounds and the share of
    negatives kept out, all out of sample); ``heldout`` is the limit the held-out half would pick itself.
    """
    t_tune = fit_recall_threshold(scores, tuning, positives, target)
    t_held = fit_recall_threshold(scores, held, positives, target)
    return {
        'target_recall': target,
        'tuning': measure(scores, tuning, positives, t_tune, **kwargs),
        'heldout': measure(scores, held, positives, t_held, **kwargs),
        'heldout_at_tuning_threshold': measure(scores, held, positives, t_tune, **kwargs),
    }


def kept_out_ids(
    by_meaning: Mapping[str, Mapping[str, float]],
    limits: Mapping[str, tuple[float, float | None]],
    ids: Collection[str],
    *,
    text_area: Mapping[str, float] | None = None,
    text_min: float | None = None,
) -> set[str]:
    """The photos of ``ids`` the product keeps out of created outputs under per-meaning ``limits``.

    ``limits`` maps a meaning to ``(photo threshold, band limit or None)``; ``by_meaning`` holds the best
    cosine of each meaning's phrases per photo (a photo with no score is below the search floor). A photo
    is out when it is a member (score >= photo threshold) or in the band (score >= band limit) unless the
    band's text gate frees it: ``text_min`` is set, the photo has a text area on record (``text_area``;
    absent means the text was not read) and that area is below ``text_min``. Contrast phrases are not
    served by the search, so membership here is the plain threshold.
    """
    out: set[str] = set()
    for name, (photo, band) in limits.items():
        scores = by_meaning.get(name, {})
        for i in ids:
            score = scores.get(i, UNSERVED)
            if score >= photo:
                out.add(i)
            elif band is not None and score >= band:
                area = None if text_area is None else text_area.get(i)
                if text_min is None or area is None or area >= text_min:
                    out.add(i)
    return out


def fit_band_limits(
    by_meaning: Mapping[str, Mapping[str, float]],
    photo_limits: Mapping[str, float],
    ids: Collection[str],
    positives: Collection[str],
    target: float = RECALL,
    *,
    text_area: Mapping[str, float] | None = None,
    text_min: float | None = None,
    step: float = BAND_STEP,
) -> dict[str, float | None]:
    """The band limit of each meaning (``None``: no band), fitted greedily on ``ids`` to hold ``target`` of the positives.

    Each round lowers one meaning's limit, from its photo threshold (or its current limit) down by
    ``step`` until at least one more positive is kept out, and takes the meaning whose lowering adds the
    most positives per ordinary photo (``added positives / (added ordinary + 1)``); it stops at the
    target, or when no meaning can add a positive. A limit never exceeds its photo threshold.
    """
    ordered = sorted(ids)
    truth = {i for i in ordered if i in positives}
    limits: dict[str, float | None] = dict.fromkeys(photo_limits)

    def out_of(trial: Mapping[str, float | None]) -> set[str]:
        return kept_out_ids(
            by_meaning,
            {n: (photo_limits[n], trial[n]) for n in photo_limits},
            ordered,
            text_area=text_area,
            text_min=text_min,
        )

    current = out_of(limits)
    lowest = min((v for m in by_meaning.values() for v in m.values()), default=0.0)
    while truth and len(current & truth) < target * len(truth) - RECALL_EPSILON:
        best: tuple[float, dict[str, float | None], set[str]] | None = None
        for name, photo in photo_limits.items():
            current_limit = limits[name]
            limit = (photo if current_limit is None else current_limit) - step
            while limit > lowest - step:
                trial = {**limits, name: round(limit, 6)}
                kept = out_of(trial)
                gained = len(kept & truth) - len(current & truth)
                if gained > 0:
                    ratio = gained / (len(kept - truth) - len(current - truth) + 1)
                    if best is None or ratio > best[0]:
                        best = (ratio, trial, kept)
                    break
                limit -= step
        if best is None:
            break
        _, limits, current = best
    return limits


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
