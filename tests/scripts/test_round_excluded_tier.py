"""The round's exclusion of a tier whose product flag is off: `py-live-burn` while OUTBOUND_COVERS_ENABLED is False
(`feature:outbound-covers` in scripts/test/tiers.toml). Dry runs only; the verdict half is in
tests/codegen/test_gate_verdict.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.scripts.test_round_sh import command_lines, run_round, sandbox, tier_headers


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['sandbox']


def switch_covers_on(sandbox: Path) -> None:
    flag = sandbox / 'src' / 'domain' / 'redaction.py'
    flag.write_text(
        flag.read_text().replace(
            'OUTBOUND_COVERS_ENABLED: Final = False', 'OUTBOUND_COVERS_ENABLED: Final = True'
        )
    )


def test_the_video_burn_tier_runs_on_the_gpu_stack_with_a_card_for_the_media_worker(
    sandbox: Path, tmp_path: Path
) -> None:
    """RR5 audit C6: the burn tests need VIDEO_SET_V_ROOT and NVENC in media-transcode-worker. Their tier runs on the
    real-engine stack of card 1 after the other GPU tiers, with the overlay that gives the worker that card, and gets
    the video set under the name the tests read (with the covers feature on: off, the tier is excluded)."""
    switch_covers_on(sandbox)
    set_v = tmp_path / 'set_v'
    set_v.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_VIDEO_SET_V={set_v}\n')
    done = run_round(
        sandbox,
        '--dry-run',
        '--only',
        'py-live-burn',
        '--inputs',
        str(inputs),
        check_returncode=True,
    )
    order = [ln for ln in done.stdout.splitlines() if ln.startswith(('== stage ', '== tier '))]
    assert [ln.split(' (')[0] for ln in order] == [
        '== stage stack-gpu-up',
        '== stage stack-gpu-key',
        '== tier py-live-burn',
        '== stage stack-gpu-down',
    ]
    lines = [ln.replace('\\', '') for ln in command_lines(done.stdout)]
    up = next(ln for ln in lines if ln.startswith('[stack-gpu-up] up'))
    run = next(ln for ln in lines if ln.startswith('[py-live-burn] pytest'))
    for line in (up, run):
        # the run selects no py-gpu: no real segmenter and no SAM 3 weights for this stack
        assert 'VERIFY_COMPOSE_OVERLAYS=compose.media-gpu.yml,compose.real-engine.yml ' in line
        assert 'SEGMENTER_GPU_ID' not in line
        assert ' OP_TEST_GPU_ID=1 ' in line
    assert 'VERIFY_COMPOSE_PROJECT=op-r3-gpu ' in run
    assert f'VIDEO_SET_V_ROOT={set_v} ' in run
    assert "-m 'live_burn'" in run
    full = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    tiers = [ln.split()[2] for ln in full.splitlines() if ln.startswith('== tier ')]
    assert tiers.index('py-live-burn') > tiers.index('rust-stack') > tiers.index('py-gpu')


def test_the_burn_tier_is_not_run_while_outbound_covers_are_off(sandbox: Path) -> None:
    """The flag is read from src/domain/redaction.py (one source of truth): off, the tier is NOT RUN with its reason,
    runs no command and brings up no stack; on, it is planned as before."""
    assert (
        'OUTBOUND_COVERS_ENABLED: Final = False'
        in (sandbox / 'src/domain/redaction.py').read_text()
    )
    off = run_round(sandbox, '--dry-run', '--only', 'py-live-burn', check_returncode=True).stdout
    assert (
        '== tier py-live-burn NOT RUN: outbound covers are off in this release '
        '(src/domain/redaction.py OUTBOUND_COVERS_ENABLED)'
    ) in off
    # no stack, no test run: only the recording of the ids the tier would select (the verdict's partition proof)
    assert [ln.split(': ')[0] for ln in command_lines(off) if ln.startswith('[py-live')] == [
        '[py-live-burn] collect-ids'
    ]
    assert '== stage' not in off
    switch_covers_on(sandbox)
    on = run_round(sandbox, '--dry-run', '--only', 'py-live-burn', check_returncode=True).stdout
    assert 'NOT RUN' not in on
    assert tier_headers(on) == ['py-live-burn']
    assert any('[py-live-burn] pytest' in ln for ln in command_lines(on))
