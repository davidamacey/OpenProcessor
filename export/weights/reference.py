"""Numeric comparison of a NumPy FP32 forward against the source framework (plan section 6.6).

A converter runs the source framework (PyTorch, Paddle, ONNX Runtime) once per module and once per final
output on two built-in public images, runs a NumPy forward built only from the written safetensors, and
hands both sets of arrays to these functions. A module that is missing, has another shape or differs by
more than ``rtol`` raises; nothing here parses a pickle or imports a framework.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


RTOL = 1e-4
MIN_IMAGES = 2


class ReferenceMismatchError(Exception):
    """The NumPy forward does not reproduce the source framework."""


def relative_error(expected: np.ndarray, actual: np.ndarray) -> float:
    """Largest absolute difference divided by the largest absolute expected value.

    Normalising by the tensor's own scale keeps a near-zero element from dominating the figure.
    """
    if expected.shape != actual.shape:
        raise ReferenceMismatchError(
            f'shape {actual.shape} differs from the source framework {expected.shape}'
        )
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    if not (np.isfinite(e).all() and np.isfinite(a).all()):
        raise ReferenceMismatchError('a non-finite value')
    scale = float(np.abs(e).max()) if e.size else 0.0
    diff = float(np.abs(a - e).max()) if e.size else 0.0
    return diff if scale == 0.0 else diff / scale


def compare(
    expected: Mapping[str, np.ndarray],
    actual: Mapping[str, np.ndarray],
    *,
    rtol: float = RTOL,
) -> dict[str, float]:
    """Relative error per name; raises if a name is missing or extra, or any error exceeds ``rtol``."""
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ReferenceMismatchError(f'names differ: missing {missing}, extra {extra}')
    errors: dict[str, float] = {}
    for name in sorted(expected):
        try:
            errors[name] = relative_error(expected[name], actual[name])
        except ReferenceMismatchError as exc:
            raise ReferenceMismatchError(f'{name}: {exc}') from exc
    over = {n: e for n, e in errors.items() if e > rtol}
    if over:
        raise ReferenceMismatchError(f'above rtol {rtol}: {over}')
    return errors


def compare_modules(
    expected: Mapping[str, np.ndarray], actual: Mapping[str, np.ndarray], *, rtol: float = RTOL
) -> dict[str, float]:
    """Per-module outputs on one input."""
    if not expected:
        raise ReferenceMismatchError('no module was compared')
    return compare(expected, actual, rtol=rtol)


def compare_final_outputs(
    expected: Mapping[str, np.ndarray], actual: Mapping[str, np.ndarray], *, rtol: float = RTOL
) -> dict[str, float]:
    """Final outputs keyed by image name; at least two images, so one lucky input cannot pass."""
    if len(expected) < MIN_IMAGES:
        raise ReferenceMismatchError(
            f'final outputs need at least {MIN_IMAGES} images, got {len(expected)}'
        )
    return compare(expected, actual, rtol=rtol)
