"""Bounds of a similarity, applied where it is computed.

Two equal unit vectors in float32 give a cosine of ``1.0000001192092896``, and an index score
derived from it overshoots the same way. The wire models keep their documented bounds, so the
value is clamped before it reaches them.
"""

from __future__ import annotations


def clamp_cosine(value: float) -> float:
    """A cosine limited to ``[-1, 1]``."""
    return max(-1.0, min(1.0, float(value)))


def clamp_unit_score(value: float) -> float:
    """An index similarity score limited to ``[0, 1]``."""
    return max(0.0, min(1.0, float(value)))
