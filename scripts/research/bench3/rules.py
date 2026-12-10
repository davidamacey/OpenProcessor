"""The protocol rules of the three-stack bed, as pure functions (plan 05 section 5.4, steps 2 to 5).

No process, no clock and no stack here, so each rule is tested on fixture numbers.

Spread follows the plan: the same-stack range over its passes, taken relative to the mean.
A difference between two stacks counts only beyond twice the larger of their absolute spreads;
a stack whose spread is above 10 % voids the row.
"""

from __future__ import annotations

import re
from statistics import fmean


LOAD_MAX = 8.0
SPREAD_MAX = 0.10
NOISE_FACTOR = 2.0
STACKS = 'ABC'
_PAIR = 'ABCCBA'

# nvidia-smi -q -d PERFORMANCE "Clocks Event Reasons" that mean the card is held back by power or heat.
# "Idle", "Applications Clocks Setting" and "Sync Boost" are not throttles.
_THROTTLE = re.compile(
    r'^\s*((?:SW|HW)\s+(?:Power Cap|Thermal Slowdown|Power Brake Slowdown|Slowdown))\s*:\s*Active\s*$',
    re.M,
)


def hold_order(repeats: int = 2) -> list[str]:
    """A B C C B A, run ``repeats`` times: each stack gets 2 * repeats passes and a linear drift cancels."""
    if repeats < 1:
        raise ValueError('repeats must be at least 1')
    return list(_PAIR) * repeats


def active_throttle_reasons(performance_text: str) -> list[str]:
    """The power or thermal reasons that read Active in ``nvidia-smi -q -d CLOCK,PERFORMANCE`` output."""
    return _THROTTLE.findall(performance_text)


def void_reason(
    *, load_start: float, load_end: float, clocks_before: str, clocks_after: str
) -> str | None:
    """Why a row is void (step 2 and 3), or None. The load check comes first."""
    for label, load in (('start', load_start), ('end', load_end)):
        if load > LOAD_MAX:
            return f'load at {label} {load:.2f} is above {LOAD_MAX:g}'
    for label, text in (('before', clocks_before), ('after', clocks_after)):
        reasons = active_throttle_reasons(text)
        if reasons:
            return f'throttle {label} the row: {", ".join(reasons)}'
    return None


def spread(values: list[float]) -> float:
    """Range over mean of one stack's passes."""
    if not values:
        raise ValueError('no values')
    mean = fmean(values)
    if mean == 0:
        return 0.0 if max(values) == min(values) else float('inf')
    return (max(values) - min(values)) / abs(mean)


def spread_void(values: list[float]) -> str | None:
    """A stack's spread above 10 % voids its row (step 5)."""
    s = spread(values)
    if s > SPREAD_MAX:
        return f'spread {s:.1%} is above {SPREAD_MAX:.0%}'
    return None


def noise_floor(values: list[float]) -> float:
    """The absolute same-stack spread of a series: the largest pass minus the smallest."""
    if not values:
        raise ValueError('no values')
    return max(values) - min(values)


def differs(a: list[float], b: list[float]) -> bool:
    """Whether stack a and stack b differ beyond noise: the mean gap above twice the larger absolute spread."""
    gap = abs(fmean(a) - fmean(b))
    return gap > NOISE_FACTOR * max(noise_floor(a), noise_floor(b))


def known_stack(stack: str) -> str:
    """The stack letter, or an error: a plan names only A, B and C."""
    if stack not in STACKS:
        raise ValueError(f'unknown stack {stack!r}: expected one of A, B, C')
    return stack


def is_private(kind: str, stack: str) -> bool:
    """DeepStream is stack B's video engine; its figures are never published (EULA section 3.I, plan 5.6)."""
    return kind == 'video' and stack == 'B'
