"""The readable-height fit of run R-DET: from exact rates per plate height to the two floors.

Pure functions (offline tests in ``tests/research_scripts/test_plate_detector.py``). A plate photo is downscaled so
its hand box has each ladder height; a reader's exact rate per height is then fitted against its G-1 bar. The rule
is registered in ``docs/research/identity_text_detector_eval.md``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

LADDER = (8, 10, 12, 14, 16, 20, 24, 32, 48)
G1_BARS = {'plate': 397 / 444, 'todays': 330 / 444}  # plan section 7, row G-1, as rates
HEIGHT_TO_VEHICLE_WIDTH = 0.06  # a plate is about 6% of a car's width (EU, 110 mm)
START_READ_MIN_PX = 16
START_VEHICLE_MIN_PX = 280


def scale_for_height(box_h: int, target_h: int) -> float | None:
    """The factor that gives a plate whose hand box is ``box_h`` px the height ``target_h``; ``None`` when it would upscale."""
    return None if box_h < target_h else target_h / box_h


def level_rates(rows: Iterable[tuple[int, bool]]) -> dict[int, dict[str, int]]:
    """``{level: {'n', 'k'}}`` from (level, exact) pairs."""
    out: dict[int, dict[str, int]] = {}
    for level, ok in rows:
        cell = out.setdefault(level, {'n': 0, 'k': 0})
        cell['n'] += 1
        cell['k'] += int(ok)
    return out


def fitted_height(rates: Mapping[int, Mapping[str, int]], bar: float) -> int | None:
    """The smallest level whose point rate meets the bar and keeps meeting it at every higher level."""
    fit: int | None = None
    for level in sorted(rates, reverse=True):
        row = rates[level]
        if not row['n'] or row['k'] / row['n'] < bar:
            break
        fit = level
    return fit


def floors(fits: Mapping[str, int | None]) -> dict[str, int | None]:
    """The plate height both readers keep their bars at, and the two constants it sets."""
    if any(v is None for v in fits.values()):
        return {
            'h_fit': None,
            'read_min_px': START_READ_MIN_PX,
            'vehicle_min_px': START_VEHICLE_MIN_PX,
        }
    h_fit = max(v for v in fits.values() if v is not None)
    return {
        'h_fit': h_fit,
        'read_min_px': h_fit,
        'vehicle_min_px': math.ceil(h_fit / HEIGHT_TO_VEHICLE_WIDTH),
    }
