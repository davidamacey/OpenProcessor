"""The shipped example plan loads under the driver's own schema, so the schema and the example cannot drift apart."""

from __future__ import annotations

from pathlib import Path

from scripts.research.bench3 import run_hold


EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / 'docker'
    / 'bench'
    / 'three_stacks'
    / 'plan_l1.example.json'
)


def test_the_example_plan_loads_and_fits_one_hold() -> None:
    plan = run_hold.load_plan(EXAMPLE)
    row = plan.rows[0]
    assert set(row.commands) == {'A', 'B', 'C'}
    assert row.level == 'L1'
    assert run_hold.estimate_hold_s(plan, 3) <= plan.hold_budget_s


def test_the_example_points_each_stack_at_its_own_engine_port() -> None:
    row = run_hold.load_plan(EXAMPLE).rows[0]
    urls = {s: c[c.index('--url') + 1] for s, c in row.commands.items()}
    assert urls == {'A': '127.0.0.1:6705', 'B': '127.0.0.1:6805', 'C': '127.0.0.1:6905'}
