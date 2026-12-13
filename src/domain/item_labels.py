"""Plain-language labels for an item's clarity score and size rank.

The thresholds live here, in the backend, so every client shows the same words.
The clarity bands follow the sale-quality stops the clarity slider has always
marked (1.1 and 1.4 of the Laplacian-variance ratio).
"""

from __future__ import annotations


CLARITY_CLEAR_MIN = 1.1
CLARITY_SHARP_MIN = 1.4
#: The share of dark or bright pixels above which a box is called dark or bright: run R5's "exposure bad" cut,
#: the same 0.25 as the culling limit's default (``DEFAULT_EXPOSURE_MAX``).
EXPOSURE_BAD_SHARE = 0.25


def clarity_label(ratio: float | None) -> str | None:
    """``soft``, ``clear`` or ``sharp`` for a blur ratio; ``None`` when unscored."""
    if ratio is None:
        return None
    if ratio < CLARITY_CLEAR_MIN:
        return 'soft'
    return 'clear' if ratio < CLARITY_SHARP_MIN else 'sharp'


def exposure_label(dark: float | None, bright: float | None) -> str | None:
    """``Dark``, ``Bright`` or ``Well exposed`` for a box's dark and bright shares; ``None`` when unmeasured.

    The larger share decides, and a box is not well exposed when it passes :data:`EXPOSURE_BAD_SHARE`."""
    if dark is None or bright is None:
        return None
    worst = max(dark, bright)
    if worst <= EXPOSURE_BAD_SHARE:
        return 'Well exposed'
    return 'Dark' if dark >= bright else 'Bright'


def rank_label(rank: int | None) -> str | None:
    """``largest`` for rank 1, then ``2nd``, ``3rd``, ``4th``…; ``None`` when unranked."""
    if rank is None or rank < 1:
        return None
    if rank == 1:
        return 'largest'
    suffix = 'th' if 10 <= rank % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(rank % 10, 'th')
    return f'{rank}{suffix}'
