"""Open-loop pacing arithmetic of plan 18 section 6.1: what a persona's rate gives each route in a turn."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from scripts.bench.sqlaudit.load.steps import Persona, Step

TURN_SECONDS: Final = 7 * 60
MAIN_PATH_CALLS: Final = 1000
P99_CALLS: Final = 300
P95_CALLS: Final = 100


def calls_in_turn(persona: Persona, step: Step, *, seconds: int = TURN_SECONDS) -> float:
    """Expected calls of ``step`` in a turn: users x rate x seconds x the step's share of the persona's weights."""
    return persona.users * persona.rate * seconds * step.weight / persona.total_weight


def reported_percentiles(calls: float) -> tuple[str, ...]:
    """Which percentiles a route with this many calls reports (6.1): p95 and p99, p95 only, or none."""
    if calls >= P99_CALLS:
        return ('p95', 'p99')
    if calls >= P95_CALLS:
        return ('p95',)
    return ()


def main_path_shortfalls(persona: Persona) -> list[tuple[str, float]]:
    """The main-path steps that get fewer than 1,000 calls in a turn at the configured users and rate."""
    return [
        (f'{s.method} {s.path}', calls)
        for s in persona.steps
        if s.main and (calls := calls_in_turn(persona, s)) < MAIN_PATH_CALLS
    ]
