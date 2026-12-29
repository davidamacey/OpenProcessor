"""The 12 GB card of a round: its engines and stack use the view of the card's profile, and the tier
`vram-table` measures an engine of its own on that card. Dry runs only."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.scripts.test_round_sh import command_lines, full_plan, run_round, sandbox, tier_headers


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['full_plan', 'sandbox']


def test_the_card_1_engines_are_built_in_the_view_of_the_cards_profile_and_the_stack_mounts_it(
    sandbox: Path,
) -> None:
    """The 12 GB stack runs engines sized as an install of its card builds them, not the test repository's
    largest batches (RR14: five preloaded models held 2.3 GiB more than an install's)."""
    done = run_round(sandbox, '--dry-run', '--only', 'py-gpu', check_returncode=True)
    lines = [ln.replace('\\', '') for ln in command_lines(done.stdout)]
    view = '<OP_TRT_TEST_MODELS>-small'
    weights = next(ln for ln in lines if ln.startswith('[build-engines-1] weights-card-1'))
    assert '--weights-only ' in weights
    assert '--models <OP_TRT_TEST_MODELS> ' in weights
    made = next(ln for ln in lines if ln.startswith('[build-engines-1] view-card-1'))
    assert f'--from <OP_TRT_TEST_MODELS> --to {view} --profile small' in made
    engines = next(ln for ln in lines if ln.startswith('[build-engines-1] engines-card-1'))
    assert f'--models {view} ' in engines
    assert lines.index(weights) < lines.index(made) < lines.index(engines)
    up = next(ln for ln in lines if ln.startswith('[stack-gpu-up] up'))
    assert f'OP_TEST_MODELS={view};' in up


def test_the_device_tests_engines_stay_in_the_test_repository(full_plan: str) -> None:
    lines = [ln.replace('\\', '') for ln in command_lines(full_plan)]
    engines = next(ln for ln in lines if ln.startswith('[build-engines-0] engines-card-2'))
    assert '--models <OP_TRT_TEST_MODELS> ' in engines
    assert not any(ln.startswith('[build-engines-0] view-card') for ln in lines)


def test_the_vram_table_measures_an_engine_of_its_own_after_the_gpu_stack_is_down(
    full_plan: str,
) -> None:
    """The live stack's engine holds models and its workers load the start list again every minute."""
    tiers = tier_headers(full_plan)
    assert tiers.index('vram-table') > tiers.index('rust-stack') > tiers.index('py-gpu')
    lines = [ln.replace('\\', '') for ln in command_lines(full_plan)]
    diff, measure = [ln for ln in lines if ln.startswith('[vram-table] ')]
    assert 'profile_test_models.sh --from <OP_TRT_TEST_MODELS> --diff' in diff
    assert 'scripts/bench/model_vram_table.sh --card 1 --tag ' in measure
    assert '--models <OP_TRT_TEST_MODELS> ' in measure
    assert '--profile small --out ' in measure
    assert lines.index(measure) > next(
        i for i, ln in enumerate(lines) if ln.startswith('[stack-gpu-down] ')
    )


def test_every_step_that_calls_the_stacks_engine_itself_names_the_harness_clients_secret(
    full_plan: str,
) -> None:
    """The engine of a stack has a clients file: a step without the secret is refused on its first call."""
    lines = [ln.replace('\\', '') for ln in command_lines(full_plan)]
    calls = [ln for ln in lines if '$(ids frame-engine)' in ln]
    own = [ln for ln in calls if ln.startswith(('[py-gpu] ', '[rust-stack] '))]
    assert [ln.split()[0] for ln in own] == ['[py-gpu]', '[rust-stack]']
    for line in own:
        name = 'OP_FRAME_ENGINE_CLIENT_SECRET_FILE='
        assert name in line, line[:200]
        value = line.split(name, 1)[1].split(';', 1)[0].split()[0]
        assert value.endswith('/stacks/op-r3-gpu/secrets/engine/clients/openprocessor'), value
