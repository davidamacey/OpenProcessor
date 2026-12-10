"""The protocol rules of the three-stack bed, as pure functions (plan 05 section 5.4, steps 2 to 5, and section 5.6).

No process, no clock and no stack here, so each rule is tested on fixture numbers.

* Order: ``A B C C B A``, repeated (``hold_order``).
* Host load: a pass whose load average at its START is above 8 is void. The end value is recorded, not judged: the
  1-minute average at the end contains the pass's own CPU work, which differs by stack (review finding 13).
* Throttling: judged over the pass, from the cumulative counters of ``nvidia-smi``'s "Clocks Event Reasons Counters"
  (microseconds the clocks were reduced, ``--query-gpu=clocks_event_reasons_counters.*``, nvidia-smi documentation
  "Section about clocks_event_reasons_counters properties"). The delta over the pass, as a fraction of its wall time,
  voids the pass when the thermal or power-brake counters moved by more than 5 %. The software power-cap fraction is
  recorded and never voids: an RTX A6000 sits at its power cap under TensorRT load and it is the same for every
  stack. An idle-state snapshot says nothing about the pass, and ``SW Power Cap`` reads Active on an idle card.
* A foreign compute process on the card voids the pass.
* Spread: range over mean of one stack's valid passes; above 10 % voids the stack, as the quietness gate.
* Privacy is an allowlist (``is_private``): a result is publishable only when everything about it is known and public.
"""

from __future__ import annotations

from statistics import fmean


LOAD_MAX = 8.0
SPREAD_MAX = 0.10
NOISE_FACTOR = 2.0
STACKS = 'ABC'
_PAIR = 'ABCCBA'

#: The counters read per pass and the ones that void a pass when they move (thermal slowdown and power brake).
COUNTERS = (
    'sw_power_cap',
    'sw_thermal_slowdown',
    'hw_thermal_slowdown',
    'hw_power_brake_slowdown',
)
VOIDING_COUNTERS = ('sw_thermal_slowdown', 'hw_thermal_slowdown', 'hw_power_brake_slowdown')
THROTTLE_VOID_FRACTION = 0.05

KINDS = frozenset({'photo', 'model', 'video', 'accuracy', 'vram'})
LEVELS = frozenset({'L1', 'L2', 'L3', 'L4'})
REFERENCES = frozenset({'', 'deepstream'})
#: Input sets whose rows may be published: plan 05 section 5.2 "Same inputs" lists exactly these public sets. Set P,
#: the NAS photos and anything else are private whatever their rows say.
PUBLIC_SETS = frozenset(
    {
        'coco_val2017_2000',
        'coco_val2017_full',
        'commons_hires_500',
        'op_bench_v1_public',
        'video_set_v',
    }
)


def hold_order(repeats: int = 2) -> list[str]:
    """A B C C B A, run ``repeats`` times: each stack gets 2 * repeats passes and a linear drift cancels."""
    if repeats < 1:
        raise ValueError('repeats must be at least 1')
    return list(_PAIR) * repeats


def counter_fractions(
    before: dict[str, int], after: dict[str, int], wall_s: float
) -> dict[str, float]:
    """Each throttle counter's delta over the pass as a fraction of the pass's wall time.

    Raises:
        ValueError: a counter is missing or went backwards (a driver reload), or the wall time is not positive.
    """
    if wall_s <= 0:
        raise ValueError('the pass wall time must be positive')
    out = {}
    for name in COUNTERS:
        if name not in before or name not in after:
            raise ValueError(f'counter {name} is missing')
        delta = after[name] - before[name]
        if delta < 0:
            raise ValueError(f'counter {name} went backwards: the driver was reset during the pass')
        out[name] = delta / (wall_s * 1e6)  # the counters are microseconds
    return out


def void_reason(
    *,
    load_start: float,
    fractions: dict[str, float],
    foreign_gpu_processes: list[str] | None = None,
) -> str | None:
    """Why a pass is void, or None. The load check comes first."""
    if load_start > LOAD_MAX:
        return f'load at start {load_start:.2f} is above {LOAD_MAX:g}'
    if foreign_gpu_processes:
        return f'foreign compute process on the card: {", ".join(foreign_gpu_processes)}'
    held = {n: fractions[n] for n in VOIDING_COUNTERS if fractions[n] > THROTTLE_VOID_FRACTION}
    if held:
        listing = ', '.join(f'{n} {f:.1%}' for n, f in sorted(held.items()))
        return (
            f'throttle during the pass: {listing} of its time (limit {THROTTLE_VOID_FRACTION:.0%})'
        )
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
    """A stack's spread above 10 % voids its row (step 5): the quietness gate."""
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


def check_row_labels(kind: str, level: str, reference: str) -> None:
    """Refuse a row whose labels are not in the closed vocabularies: a typo must never decide privacy."""
    if kind not in KINDS:
        raise ValueError(f'unknown row kind {kind!r}: expected one of {sorted(KINDS)}')
    if level not in LEVELS:
        raise ValueError(f'unknown level {level!r}: expected one of {sorted(LEVELS)}')
    if reference not in REFERENCES:
        raise ValueError(f'unknown reference {reference!r}: expected one of {sorted(REFERENCES)}')


def is_private(*, kind: str, level: str, stack: str, set_name: str, reference: str = '') -> bool:
    """Whether a result is private. Publishable only when every fact about it is known and public.

    Private unless: the kind, level and reference are in their vocabularies; the input set is on the public
    allowlist (set P, the NAS photos and every unknown name are private); the row is not stack B's video engine
    (DeepStream; EULA section 3.I, plan 05 section 5.6), which covers every L4 row of B whatever its kind; and the row
    is not scored against DeepStream output (``reference == 'deepstream'``: competitive analysis relating to the SDK).
    """
    if kind not in KINDS or level not in LEVELS or reference not in REFERENCES:
        return True
    if stack not in STACKS or set_name not in PUBLIC_SETS:
        return True
    if reference == 'deepstream':
        return True
    return stack == 'B' and (kind == 'video' or level == 'L4')


def set_is_public(set_name: str) -> bool:
    """Whether an input set may appear in a published row."""
    return set_name in PUBLIC_SETS
