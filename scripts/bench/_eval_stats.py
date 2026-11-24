"""Interval statistics shared by the library evaluation scripts (one copy; scripts import it)."""

from __future__ import annotations

from typing import Any

from scipy.stats import beta, binomtest


CONFIDENCE = 0.95


def clopper_pearson(k: int, n: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """One-sided ``confidence`` bounds ``(lower, upper)`` of a rate of ``k`` successes in ``n`` trials.

    Each bound is a one-sided exact bound, so (lower, upper) together cover 90 % when ``confidence`` is 0.95.
    """
    if n == 0:
        return (0.0, 1.0)
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(confidence, k + 1, n - k))
    return (lower, upper)


def wilson(k: int, n: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """Two-sided Wilson score interval ``(lower, upper)`` of a rate of ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 1.0)
    ci = binomtest(k, n).proportion_ci(confidence_level=confidence, method='wilson')
    return (float(ci.low), float(ci.high))


def rate(k: int, n: int) -> dict[str, Any]:
    """A rate with its counts and Clopper-Pearson bounds."""
    lower, upper = clopper_pearson(k, n)
    return {
        'k': int(k),
        'n': int(n),
        'rate': k / n if n else None,
        'lower95': lower,
        'upper95': upper,
    }
