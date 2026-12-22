"""The build phase of the test round (`scripts/test/lib/round_build.sh`) and what a tier needs before it starts.
Nothing here runs a tier or a container."""

from __future__ import annotations

from tests.scripts.test_round_sh import command_lines, full_plan


__all__ = ['full_plan']  # a fixture of the round tests, used by name below


def test_the_device_tier_takes_a_small_timing_budget(full_plan: str) -> None:
    line = next(
        ln for ln in command_lines(full_plan) if ln.startswith('[rust-gpu-device] runner')
    ).replace('\\', '')
    assert 'export OP_PERMODEL_BUDGET_MS=2000; scripts/test/gpu_device_tests.sh' in line
