"""Candidate colour rules over the per-photo statistics of ``photo_stats.py``.

A rule answers, per photo and colour, a strength (``[N, 11]`` float) and whether the photo has the colour
(``[N, 11]`` bool, at most :data:`MAX_COLOURS` per photo, the strongest first). The strengths are what
rule (e) orders a single-colour filter by.

* ``a_current``: the product today (``src/domain/colours.py`` ``pick_colours``): the pixel share under
  the CSS-prototype table, at least 0.08, or 0.4 for black, white and grey; up to three.
* ``b_floor``: (a) but a pixel counts toward a hue colour only at chroma of at least ``chroma_floor``
  and the hue share must reach ``hue_min``.
* ``c_neutral``: (b), and black, white or grey only when the photo is low-chroma overall (at most
  ``chromatic_max`` of its pixels at or above the floor) and the neutral has ``neutral_min``.
* ``d_lch``: (c) on the ``lch`` naming model, with hue strengths weighted by chroma
  (``min(C / chroma_full, 1)``) so that a muted pixel counts less than a vivid one.
* ``d_lch_centre``: (d) with the strength the mean of the whole picture's and the centre box's.

Chroma weighting and the low-chroma floor follow common dominant-colour practice (a hue is not read
from near-grey pixels; vividness counts): see the plan's sources section.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import colour_models as models
import numpy as np


if TYPE_CHECKING:
    from pathlib import Path


MAX_COLOURS = 3
COUNT = len(models.NAMES)
NEUTRAL = models.NEUTRAL


class Stats:
    """The sparse cell histograms of ``photo_stats.py`` and the shares they give."""

    def __init__(self, path: Path) -> None:
        z = np.load(path)
        self.files = [str(f) for f in z['files']]
        self.taken = [str(t) for t in z['taken']]
        self.thumb = z['thumb']
        offsets = z['offsets']
        self.n = len(self.files)
        self.cells = z['cells'].astype(np.int64)
        self.whole = z['whole'].astype(np.float64)
        self.centre = z['centre'].astype(np.float64)
        self.photo = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(offsets))
        self.total = np.bincount(self.photo, weights=self.whole, minlength=self.n)
        self.total_centre = np.bincount(self.photo, weights=self.centre, minlength=self.n)
        self._cache: dict[tuple[object, ...], np.ndarray] = {}
        """Shares and per-photo values already computed, by what they were computed from."""

    def per_photo(self, cell_value: np.ndarray, *, centre: bool = False) -> np.ndarray:
        """The pixel-weighted mean of a per-cell value, per photo."""
        counts = self.centre if centre else self.whole
        s = np.bincount(self.photo, weights=counts * cell_value[self.cells], minlength=self.n)
        return s / (self.total_centre if centre else self.total)

    def shares(
        self, key: str, cls: np.ndarray, weight: np.ndarray | None, *, centre: bool = False
    ) -> np.ndarray:
        """``[N, 11]``: per colour, the sum of the cell ``weight`` (1 when ``None``) over the photo's
        pixels of that colour, over the photo's pixels."""
        ck = (key, centre)
        if ck not in self._cache:
            counts = self.centre if centre else self.whole
            w = counts if weight is None else counts * weight[self.cells]
            # a model may leave a cell unnamed (models.NONE): a 12th bucket, dropped
            idx = self.photo * (COUNT + 1) + cls[self.cells].astype(np.int64)
            s = np.bincount(idx, weights=w, minlength=self.n * (COUNT + 1))
            s = s.reshape(self.n, COUNT + 1)[:, :COUNT]
            self._cache[ck] = s / (self.total_centre if centre else self.total)[:, None]
        return self._cache[ck]


@dataclass(frozen=True)
class Rule:
    name: str
    model: str = 'current'
    hue_min: float = 0.08
    neutral_min: float = 0.4
    chroma_floor: float = 0.0
    chromatic_max: float = 1.0
    chroma_full: float = 0.0
    """0: no chroma weighting; else a hue pixel weighs ``min(C / chroma_full, 1)``."""
    centre: float = 0.0
    """Weight of the centre box's shares in the strength (0: the whole picture only)."""
    rank_model: str = ''
    """When set, membership uses ``model``'s plain shares and the order uses this model's weighted ones."""


def _table(model: str) -> np.ndarray:
    return np.asarray(models.MODELS[model](), dtype=np.uint8)


def strengths(stats: Stats, rule: Rule) -> np.ndarray:
    cls = _table(rule.model)
    _, chroma, _ = models.cell_lch()
    hue_cell = ~np.append(NEUTRAL, False)[cls]
    weight = models.WEIGHTS[rule.model]() if rule.model in models.WEIGHTS else np.ones(models.CELLS)
    if rule.chroma_floor:
        weight = np.where(hue_cell & (chroma < rule.chroma_floor), 0.0, weight)
    if rule.chroma_full:
        weight = np.where(hue_cell, weight * np.minimum(chroma / rule.chroma_full, 1.0), weight)
    key = f'{rule.model}|{rule.chroma_floor}|{rule.chroma_full}'
    s = stats.shares(key, cls, weight)
    if rule.centre:
        s = (1 - rule.centre) * s + rule.centre * stats.shares(key, cls, weight, centre=True)
    return s


def rank_strengths(stats: Stats, rule: Rule) -> np.ndarray:
    """The strengths a colour's list is ordered by: ``rank_model``'s when the rule names one."""
    return strengths(stats, replace(rule, model=rule.rank_model) if rule.rank_model else rule)


def chromatic_fraction(stats: Stats, floor: float) -> np.ndarray:
    """The share of each photo's pixels with chroma of at least ``floor``."""
    key = ('chromatic', floor)
    if key not in stats._cache:
        _, chroma, _ = models.cell_lch()
        stats._cache[key] = stats.per_photo((chroma >= floor).astype(np.float64))
    return stats._cache[key]


def members(stats: Stats, rule: Rule, s: np.ndarray | None = None) -> np.ndarray:
    s = strengths(stats, rule) if s is None else s
    keep = np.where(NEUTRAL[None, :], s >= rule.neutral_min, s >= rule.hue_min)
    if rule.chromatic_max < 1.0:
        low_chroma = chromatic_fraction(stats, rule.chroma_floor or 12.0) <= rule.chromatic_max
        keep &= ~NEUTRAL[None, :] | low_chroma[:, None]
    # at most three, the strongest first
    ranked = np.where(keep, s, -1.0)
    order = np.argsort(-ranked, axis=1, kind='stable')
    top = np.zeros_like(keep)
    rows = np.arange(stats.n)[:, None]
    top[rows, order[:, :MAX_COLOURS]] = True
    return keep & top


RULES: dict[str, Rule] = {
    'a_current': Rule('a_current'),
    'b_floor': Rule('b_floor', chroma_floor=15.0, hue_min=0.15),
    'c_neutral': Rule(
        'c_neutral', chroma_floor=15.0, hue_min=0.15, neutral_min=0.5, chromatic_max=0.25
    ),
    'd_lch': Rule(
        'd_lch',
        model='lch',
        chroma_floor=12.0,
        chroma_full=40.0,
        hue_min=0.10,
        neutral_min=0.5,
        chromatic_max=0.25,
    ),
}
RULES['d_lch_centre'] = replace(RULES['d_lch'], name='d_lch_centre', centre=0.5)
RULES['d_lch2'] = Rule(
    'd_lch2', model='lch2', chroma_floor=8.0, hue_min=0.10, neutral_min=0.5, chromatic_max=0.30
)
RULES['d_lch2_centre'] = replace(RULES['d_lch2'], name='d_lch2_centre', centre=0.5)
# tuned on the first half of the truth set (evaluate.py --tune d_lch2_centre): F0.5 0.69 tune, 0.64 held out
RULES['e_lch2_w60'] = replace(
    RULES['d_lch2_centre'],
    name='e_lch2_w60',
    hue_min=0.08,
    neutral_min=0.35,
    chromatic_max=1.0,
    chroma_full=60.0,
)
# the same without chroma weighting: the engine needs no weighted counts
RULES['e_lch2'] = replace(RULES['e_lch2_w60'], name='e_lch2', chroma_full=0.0)
# the lch3 model with e_lch2's thresholds and centre weighting (tune_borders.py). With the weights
# off by default (Lch3Params) the order is the plain centre-weighted share as well.
RULES['f_lch3'] = replace(RULES['e_lch2'], name='f_lch3', model='lch3', chroma_floor=0.0)
RULES['g_lch3'] = replace(RULES['f_lch3'], name='g_lch3', model='lch3_plain', rank_model='lch3')
