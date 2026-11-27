"""The pure rules of the ranking that learns from saved and dismissed memories.

After enough choices the library fits the weights of its memory score to them (``services/library/memories/
ranking.py`` does the fit). Everything that decides what the fit may do lives here, with no database and no
fitting library: the split of the choices by time, the bounds around the default weights, the check that
decides whether a fit is offered at all, and the state a stored fit moves to.

The ranking changes which memories are surfaced first, nothing else. It reads the stored terms of memories the
person decided and writes weights; it holds no knowledge of what is excluded, and it is off until a person
turns it on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.domain.memory_scoring import GAINS


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

MIN_DECISIONS: Final = 50
"""The fewest saved and dismissed memories a fit is made from."""
MIN_PER_CLASS: Final = 10
"""The fewest saved, and the fewest dismissed, in the part a fit learns from; also the fewest rows in the part it
is checked on."""
HELDOUT_SHARE: Final = 0.2
"""The newest share of the choices, kept back to check the fit."""
MIN_GAIN: Final = 0.03
"""The gain in AUC on the held-out choices a fit needs before the product offers it. The evaluation gate asks for
a stricter 0.05 on scripted tastes; the two differ on purpose."""
LOW: Final = 0.5
HIGH: Final = 2.0
"""A fitted weight stays between ``LOW`` and ``HIGH`` times its default."""
MAX_DECISIONS: Final = 5_000
"""The most decisions one fit reads (the newest)."""
REFIT_EVERY: Final = 10
"""A fit starts after the nightly pick when the decisions grew by this many since the last fit."""
FITTED: Final = GAINS
"""The terms whose weights are fitted. ``recently_shown`` (w7) and the show-less penalty are never fitted."""
TOLERANCE: Final = 1e-9

Verdict = Literal['not_enough', 'no_gain', 'offered']
State = Literal['not_enough', 'no_gain', 'offered', 'on', 'off']


@dataclass(frozen=True)
class Decision:
    """A memory the person saved or dismissed, with the terms of its score and when they decided."""

    entity_key: int
    kind: str
    saved: bool
    terms: Mapping[str, float]
    decided_at: dt.datetime
    claim_id: int


def split_by_time(
    rows: Sequence[Decision], share: float = HELDOUT_SHARE
) -> tuple[list[Decision], list[Decision]]:
    """``(train, held_out)``: the oldest choices to learn from, the newest ``share`` to check on. Ordered by the
    time of the decision, then by claim id, so the split is the same for the same choices."""
    ordered = sorted(rows, key=lambda r: (r.decided_at, r.claim_id))
    held = round(len(ordered) * share)
    cut = len(ordered) - held
    return ordered[:cut], ordered[cut:]


def bounded(learned: Mapping[str, float], defaults: Mapping[str, float]) -> dict[str, float]:
    """The fitted weights of :data:`FITTED`: scaled so they sum as the defaults do, then each kept between
    ``LOW`` and ``HIGH`` times its default (a negative or zero fit lands on the lower bound). Fits that sum to
    nothing or less carry no usable scale: the defaults are returned."""
    total = sum(learned[name] for name in FITTED)
    if total <= 0:
        return {name: defaults[name] for name in FITTED}
    factor = sum(defaults[name] for name in FITTED) / total
    return {
        name: min(max(learned[name] * factor, LOW * defaults[name]), HIGH * defaults[name])
        for name in FITTED
    }


def linear(terms: Mapping[str, float], weights: Mapping[str, float]) -> float:
    """The weighted sum of the fitted terms: the order a set of weights gives the memories."""
    return sum(weights[name] * terms[name] for name in FITTED)


def within_bounds(weights: Mapping[str, float], defaults: Mapping[str, float]) -> bool:
    """Whether every fitted weight lies between ``LOW`` and ``HIGH`` times its default."""
    return all(
        LOW * defaults[name] - TOLERANCE <= weights[name] <= HIGH * defaults[name] + TOLERANCE
        for name in FITTED
    )


def verdict(
    n: int,
    n_heldout: int,
    auc_default: float | None,
    auc_learned: float | None,
    *,
    train_saved: int,
    train_dismissed: int,
) -> Verdict:
    """What a fit is worth. ``not_enough``: under :data:`MIN_DECISIONS` choices, under :data:`MIN_PER_CLASS` of
    either class in the training part, or a held-out part with fewer than :data:`MIN_PER_CLASS` rows or one
    class (its AUCs are ``None``). ``no_gain``: the fitted weights beat the defaults on the held-out part by
    less than :data:`MIN_GAIN`. Else ``offered``."""
    if (
        n < MIN_DECISIONS
        or min(train_saved, train_dismissed) < MIN_PER_CLASS
        or n_heldout < MIN_PER_CLASS
        or auc_default is None
        or auc_learned is None
    ):
        return 'not_enough'
    if auc_learned - auc_default < MIN_GAIN - TOLERANCE:
        return 'no_gain'
    return 'offered'


def state_after_fit(previous: State, outcome: Verdict) -> State:
    """The state a stored fit moves to. A fit never turns the ranking on; it keeps it on only while the new
    check still shows a gain. Without a gain the state is the verdict, which the status explains."""
    if outcome == 'offered':
        return 'on' if previous == 'on' else 'offered'
    return outcome


def grown(decisions: int, at_last_fit: int) -> bool:
    """Whether the decisions grew by :data:`REFIT_EVERY` since the last fit (the newest :data:`MAX_DECISIONS`
    are all a fit reads, so more than that never counts as growth)."""
    return min(decisions, MAX_DECISIONS) - at_last_fit >= REFIT_EVERY
