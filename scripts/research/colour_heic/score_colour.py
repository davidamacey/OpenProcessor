"""Run R6: cosine of each sRGB photo's vector against its Display P3 twin, conversion on and off.

Reads the arrays of engine_vectors.py; prints and writes one JSON summary (counts and scores only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


BAR = 0.99
SEED = 20261120
RESAMPLES = 10_000


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine of row i of ``a`` with row i of ``b``."""
    if a.shape != b.shape:
        raise ValueError(f'shapes differ: {a.shape} vs {b.shape}')
    num = np.einsum('ij,ij->i', a.astype(np.float64), b.astype(np.float64))
    den = np.linalg.norm(a, axis=1).astype(np.float64) * np.linalg.norm(b, axis=1)
    return np.asarray(num / den, np.float64)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95% interval of k of n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def paired_bootstrap(diff: np.ndarray, resamples: int = RESAMPLES) -> tuple[float, float]:
    """95% interval of the mean of paired differences."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(cos: np.ndarray) -> dict[str, object]:
    """Counts and quantiles of one arm against the bar."""
    ok = int((cos >= BAR).sum())
    lo, hi = wilson(ok, len(cos))
    q = np.percentile(cos, [0, 1, 5, 50]).tolist()
    return {
        'n': len(cos),
        'at_bar': ok,
        'rate': ok / len(cos),
        'wilson95': [lo, hi],
        'min_p1_p5_median': q,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vectors', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    ref = np.load(args.vectors / 'srgb.npy')
    on = cosine_rows(ref, np.load(args.vectors / 'on.npy'))
    off = cosine_rows(ref, np.load(args.vectors / 'off.npy'))
    result = {
        'bar': BAR,
        'on': summarise(on),
        'off': summarise(off),
        'mean_on_minus_off': float((on - off).mean()),
        'mean_diff_bootstrap95': paired_bootstrap(on - off),
        'bar_met': bool((on >= BAR).all()),
    }
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
