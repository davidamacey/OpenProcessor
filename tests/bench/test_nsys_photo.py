"""scripts/bench/nsys_photo.py: argument handling and the command lines it would run (nothing is launched)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.bench import nsys_photo


if TYPE_CHECKING:
    from pathlib import Path


BASE = [
    '--engine-binary', '/b/op-frame-engine', '--loadgen-binary', '/b/op-fe-loadgen', '--plan-file', 'plan.json',
    '--list', 'photos.list', '--model-dir', '/m', '--out-dir', '/out', '--gpu-index', '2',
]  # fmt: skip


def test_commands_follow_the_documented_nsys_switches() -> None:
    plan = nsys_photo.build(nsys_photo.parse_args(BASE))
    profile = plan.profile
    assert profile[:3] == ['nsys', 'profile', '--trace=cuda,nvtx']
    assert {'--sample=none', '--cpuctxsw=none', '--duration=240', '--force-overwrite=true'} <= set(
        profile
    )
    # without --pipeline the engine binary exits, and nsys traces nothing
    assert profile[-5:] == [
        '-o', '/out/photo_full_200', '/b/op-frame-engine', '--pipeline', 'gpu',
    ]  # fmt: skip
    assert plan.stats[-1] == '/out/photo_full_200.nsys-rep'
    assert 'cuda_gpu_mem_time_sum' in plan.stats[3]
    assert plan.env['CUDA_VISIBLE_DEVICES'] == '2'
    assert plan.loadgen[plan.loadgen.index('--in-flight') + 1] == '4'


def test_dry_run_prints_and_launches_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    assert nsys_photo.main([*BASE, '--dry-run']) == 0
    out = capsys.readouterr().out
    assert out.startswith('profile: nsys profile')
    assert out.splitlines()[0].endswith('/b/op-frame-engine --pipeline gpu')
    assert 'stats: nsys stats' in out


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        nsys_photo.parse_args(['--help'])
    assert exc.value.code == 0
    assert '--dry-run' in capsys.readouterr().out


@pytest.mark.parametrize('bad', [['--photos', '0'], ['--duration', '30'], ['--in-flight', '0']])
def test_bad_numbers_are_refused(bad: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        nsys_photo.parse_args([*BASE, *bad])
    assert exc.value.code == 2


def test_the_card_has_no_default(capsys: pytest.CaptureFixture[str]) -> None:
    at = BASE.index('--gpu-index')
    with pytest.raises(SystemExit) as exc:
        nsys_photo.parse_args(BASE[:at] + BASE[at + 2 :])
    assert exc.value.code == 2
    assert '--gpu-index' in capsys.readouterr().err


def test_a_short_list_is_refused_before_anything_starts(tmp_path: Path) -> None:
    photos = tmp_path / 'p.list'
    photos.write_text('a.jpg\nb.jpg\n')
    args = nsys_photo.parse_args([*BASE, '--list', str(photos), '--out-dir', str(tmp_path / 'o')])
    assert nsys_photo.run(args) == 2
