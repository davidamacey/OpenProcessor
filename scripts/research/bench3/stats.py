"""Summary statistics of the three-stack bed: medians with distribution-free intervals and paired ratios.

Method (plan 05 section 5.4, step 5):

* A stack's figure is the **median** of its valid passes. Its interval is the order-statistic interval
  ``[x(k), x(n+1-k)]``: the number of observations below the true median is Binomial(n, 1/2), so that interval covers
  the median with probability ``1 - 2 * P(Bin(n, 1/2) <= k - 1)``, whatever the distribution (the sign-test interval;
  Hoefler and Belli, "Scientific Benchmarking of Parallel Computing Systems: Twelve Ways to Tell the Masses",
  SC'15, recommend medians with nonparametric intervals and note that they need more than five measurements). The widest choice ``k = 1`` is ``[min, max]``: with four passes it covers
  87.5 %, which is what the old "range over four passes" rule already was; it is now reported as that.
* A comparison is a **paired ratio**: one ratio per ``A B C C B A`` block, from the block's mean of each stack's two
  symmetric passes (which cancels a linear drift), then the median of the block ratios with a percentile-bootstrap
  interval (Georges, Buytaert and Eeckhout, "Statistically Rigorous Java Performance Evaluation", OOPSLA 2007,
  doi:10.1145/1297027.1297033: intervals over repeated runs, never a single number; Kalibera and Jones, "Rigorous
  Benchmarking in Reasonable Time", ISMM 2013, doi:10.1145/2464157.2464160: report the speed-up with an effect-size
  interval and repeat at the level that varies most, here the stack restart). The resampling unit is the block, so
  blocks of different restarts pool and their between-restart variation widens the interval.
* Fewer than :data:`MIN_BLOCKS` blocks give no interval at all: the ratio is reported as ``insufficient``.

No clock, no process here: every function is pure and the bootstrap takes its seed.
"""

from __future__ import annotations

import math
import random
from statistics import fmean, median


MIN_BLOCKS = 3
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261210
CONFIDENCE = 0.95

#: Units where a larger number is better; every other unit (ms, s, MiB, ratios of time) is smaller-is-better.
_HIGHER_IS_BETTER = ('/s', '/h', 'per_s', 'per wall hour', 'hours/hour', 'agreement', 'map', 'f1')


def higher_is_better(unit: str) -> bool:
    """Whether a larger value of ``unit`` is the better one (images/s, video hours per wall hour)."""
    text = unit.lower()
    return any(marker in text for marker in _HIGHER_IS_BETTER)


def _binom_cdf(k: int, n: int) -> float:
    """P(Bin(n, 1/2) <= k)."""
    if k < 0:
        return 0.0
    return float(sum(math.comb(n, i) for i in range(min(k, n) + 1)) / 2**n)


def median_interval(values: list[float], confidence: float = CONFIDENCE) -> dict[str, float]:
    """The median and the order-statistic interval of it, with its actual coverage.

    The interval is the narrowest ``[x(k), x(n+1-k)]`` whose coverage is at least ``confidence``; when even
    ``[min, max]`` does not reach it (n below 6 at 95 %), that widest interval is returned with its true coverage.
    """
    n = len(values)
    if n == 0:
        raise ValueError('no values')
    ordered = sorted(values)
    best_k = 1
    for k in range(1, (n + 1) // 2 + 1):
        if 1.0 - 2.0 * _binom_cdf(k - 1, n) >= confidence:
            best_k = k
        else:
            break
    coverage = 1.0 - 2.0 * _binom_cdf(best_k - 1, n)
    return {
        'median': float(median(ordered)),
        'lo': ordered[best_k - 1],
        'hi': ordered[n - best_k],
        'coverage': max(coverage, 0.0),
        'n': float(n),
    }


def block_ratios(
    x: dict[tuple[str, int], list[float]], y: dict[tuple[str, int], list[float]], per_block: int = 2
) -> list[float]:
    """Ratio x / y for each block both stacks have every pass of (``per_block`` valid passes), keyed (hold, block)."""
    ratios = []
    for key in sorted(set(x) & set(y)):
        vx, vy = x[key], y[key]
        if len(vx) == per_block and len(vy) == per_block and fmean(vy) != 0:
            ratios.append(fmean(vx) / fmean(vy))
    return ratios


def bootstrap_median_ci(
    values: list[float],
    *,
    confidence: float = CONFIDENCE,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Median of ``values`` and its percentile-bootstrap interval, resampling the values with replacement."""
    if not values:
        raise ValueError('no values')
    rng = random.Random(seed)  # nosec B311  a seeded resampler, not a secret
    n = len(values)
    meds = sorted(median(rng.choices(values, k=n)) for _ in range(resamples))
    tail = (1.0 - confidence) / 2.0
    lo = meds[math.floor(tail * resamples)]
    hi = meds[min(resamples - 1, math.ceil((1.0 - tail) * resamples) - 1)]
    return {'median': float(median(values)), 'lo': lo, 'hi': hi, 'n': float(n)}


def paired_ratio(
    x: dict[tuple[str, int], list[float]], y: dict[tuple[str, int], list[float]]
) -> dict[str, object]:
    """The paired x / y ratio over blocks: median, bootstrap interval, block count, and whether it is conclusive."""
    ratios = block_ratios(x, y)
    if len(ratios) < MIN_BLOCKS:
        return {'status': 'insufficient', 'blocks': len(ratios), 'need': MIN_BLOCKS}
    ci = bootstrap_median_ci(ratios)
    return {
        'status': 'compared',
        'blocks': len(ratios),
        'ratio': ci['median'],
        'lo': ci['lo'],
        'hi': ci['hi'],
        'excludes_one': ci['lo'] > 1.0 or ci['hi'] < 1.0,
        'block_ratios': ratios,
    }
