"""The judge of the speed tiers (scripts/bench/speed_bar_judge.py, audit 28 Dec 2026, C5): the round measured speed
and compared it with nothing, so a slower engine passed."""

from __future__ import annotations

import json
import tomllib
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import speed_bar_judge as judge
from tests.scripts.test_round_real import REPO
from tests.scripts.test_round_release import (
    SPEED_INPUTS,
    SPEED_PHOTO_COUNT,
    command_lines,
    release_shell,
    stubbed_run,
)


if TYPE_CHECKING:
    from pathlib import Path

CARD = 'Card A'
STAMP = '1228090000'


def _bars(tmp_path: Path, text: str) -> list[str]:
    path = tmp_path / 'bars.toml'
    path.write_text(text)
    return ['--bars', str(path)]


def _image_bar(rate: float, preset: str = 'full') -> str:
    return f'[[image]]\npreset = "{preset}"\ncard = "{CARD}"\nexecutor = "rust"\nphotos_per_s = {rate}\n'


def _run(rate: float, *, stamp: str = STAMP, status: str = 'complete') -> dict[str, Any]:
    return {
        'label': 'speed-rust-full',
        'run_tag': f'r3-rust-full-1-{stamp}',
        'status': status,
        'photos_per_s_full': rate,
        'gate_before': {'load1': 3.5, 'gpu': {'name': CARD}},
    }


def _image(
    tmp_path: Path, bars: str, *runs: dict[str, Any], cells: tuple[str, ...] = ('rust:full',)
) -> int:
    rows = tmp_path / 'rows.jsonl'
    rows.write_text(''.join(json.dumps(r) + '\n' for r in runs))
    args = [*_bars(tmp_path, bars), 'image', '--rows', str(rows), '--stamp', STAMP]
    for cell in cells:
        args += ['--cell', cell]
    return judge.main(args)


def test_a_report_a_fifth_slower_than_its_bar_is_red(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _image(tmp_path, _image_bar(100), _run(80), _run(80)) == judge.RED
    assert '80 % RED' in capsys.readouterr().out


@pytest.mark.parametrize('rate', [90.0, 130.0])
def test_a_rate_at_or_above_nine_tenths_of_the_bar_is_green(tmp_path: Path, rate: float) -> None:
    assert _image(tmp_path, _image_bar(100), _run(rate)) == judge.GREEN


def test_the_repeats_are_judged_by_their_median_and_the_load_is_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _image(tmp_path, _image_bar(100), _run(60), _run(95), _run(96)) == judge.GREEN
    assert 'load 3.5' in capsys.readouterr().out


def test_a_cell_with_no_bar_is_not_green_and_shows_what_was_measured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _image(tmp_path, _image_bar(100, preset='photo_library'), _run(80)) == judge.NOT_PROVEN
    out = capsys.readouterr().out
    assert 'no bar yet' in out
    assert '80 photos/s' in out


def test_a_red_cell_outranks_a_cell_with_no_bar(tmp_path: Path) -> None:
    other = {**_run(50), 'label': 'speed-auto-full'}
    assert (
        _image(tmp_path, _image_bar(100), _run(50), other, cells=('auto:full', 'rust:full'))
        == judge.RED
    )


def test_a_run_of_an_earlier_stamp_or_an_unfinished_one_is_no_measurement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, stalled = _run(100, stamp='1227000000'), _run(100, status='complete_stalled')
    assert _image(tmp_path, _image_bar(100), old, stalled) == judge.NOT_PROVEN
    assert 'no measurement' in capsys.readouterr().out


def _video(tmp_path: Path, bar: float, rate: float, void: str | None = None) -> int:
    out = tmp_path / 'video'
    out.mkdir()
    rows = {'video-16': {'stacks': {'C': {'median': rate, 'void': void}}}}
    (out / 'video_summary_h.json').write_text(json.dumps({'rows': rows}))
    bars = f'[[video]]\nstreams = 16\ncard = "{CARD}"\nexecutor = "rust"\nvideo_hours_per_hour = {bar}\n'
    args = [*_bars(tmp_path, bars), 'video', '--out-dir', str(out), '--card', CARD]
    return judge.main([*args, '--executor', 'rust', '--streams', '16'])


@pytest.mark.parametrize(
    ('rate', 'void', 'code'),
    [(100.0, None, judge.GREEN), (80.0, None, judge.RED), (100.0, 'spread', judge.NOT_PROVEN)],
)
def test_a_video_row_is_judged_and_a_void_row_is_not_measured(
    tmp_path: Path, rate: float, void: str | None, code: int
) -> None:
    assert _video(tmp_path, 100, rate, void) == code


def test_two_bars_for_one_cell_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='two image bars'):
        _image(tmp_path, _image_bar(100) + _image_bar(10), _run(80))


@pytest.mark.parametrize('kind', ['image', 'video'])
def test_the_tracked_bar_file_reads(kind: str) -> None:
    assert all(rate > 0 for rate in judge.load_bars(judge.BARS, kind).values())


# -- the speed tiers run it ----------------------------------------------------------------------------------


def _needs(tier: str) -> list[str]:
    table = tomllib.loads((REPO / 'scripts' / 'test' / 'tiers.toml').read_text())
    return next(t for t in table['tier'] if t['name'] == tier)['needs']


def test_the_speed_tiers_declare_the_inputs_they_read() -> None:
    assert 'input:OP_CMP_DATA_ROOT' in _needs('speed-image')
    assert 'input:OP_R3_SPEED_CLIPS' in _needs('speed-video')


def test_each_speed_tier_ends_on_the_judge_of_its_own_cells(tmp_path: Path) -> None:
    done = release_shell(tmp_path, 'release_speed', SPEED_INPUTS)
    assert done.returncode == 0, done.stderr
    steps = [ln for ln in command_lines(done.stdout) if 'speed_bar_judge.py' in ln]
    assert [ln.split()[0] for ln in steps] == ['[speed-image]', '[speed-video]']
    for cell in ('auto:full', 'auto:photo_library', 'rust:full', 'rust:photo_library'):
        assert f'--cell {cell}' in steps[0]
    assert '--streams 1 --streams 6 --streams 16' in steps[1]


def test_the_video_judge_step_reads_the_card_and_the_executor_of_the_running_engine(
    tmp_path: Path,
) -> None:
    stubs = (
        'docker() { case $1 in ps) echo engine123 ;; inspect) printf "A=1\\nOP_FRAME_ENGINE_EXECUTOR=rust\\n" ;; esac; }\n'
        'nvidia-smi() { [[ $* == *uuid* ]] && echo GPU-0000 || echo "Card A"; }\n'
        'export -f docker nvidia-smi'
    )
    # the step `exec`s the interpreter, so the stand-in is a file
    judged = tmp_path / 'judged'
    judged.write_text('#!/bin/bash\nprintf "%s|" "$@"\n')
    judged.chmod(0o755)
    call = f'PY={judged}; INST_GPU=2; bash -c "$(_speed_video_bar /reports/video)"'
    done = release_shell(tmp_path, call, {}, before=stubs)
    assert done.returncode == 0, done.stderr
    assert (
        'scripts/bench/speed_bar_judge.py|video|--out-dir|/reports/video|--card|Card A|--executor|rust|'
        '--streams|1|--streams|6|--streams|16|'
    ) in done.stdout


def test_the_judge_steps_run_as_written(tmp_path: Path) -> None:
    coco = tmp_path / 'data' / 'op-bench-v1' / 'images' / 'coco'
    coco.mkdir(parents=True)
    for n in range(SPEED_PHOTO_COUNT):
        (coco / f'{n:012d}.jpg').write_text('x')
    inputs = SPEED_INPUTS | {'OP_CMP_DATA_ROOT': str(tmp_path / 'data')}
    calls = stubbed_run(tmp_path, 'release_speed', inputs)
    image, video = [c for c in calls if 'speed_bar_judge.py' in c]
    assert '--cell rust:full' in image
    assert '--card GPU-0000' in video  # the stand-in nvidia-smi answers every query with this
    status = dict(
        ln.split('\t')[:2] for ln in (tmp_path / 'round' / 'status.tsv').read_text().splitlines()
    )
    assert (status['speed-image'], status['speed-video']) == ('0', '0')
