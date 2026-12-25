"""scripts/bench/engine_speed/report.py: the judged comparison of repeated passes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.bench.engine_speed import report


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def leg(tmp_path: Path, name: str, rate: float, *, failed: int = 0) -> Path:
    path = tmp_path / f'{name}.jsonl'
    row = {'label': 's|p|32', 'photos_per_s': rate, 'p50_ms': 10.0, 'failed': failed}
    path.write_text(json.dumps(row) + '\n')
    return path


def compare(capsys: pytest.CaptureFixture[str], base: list[Path], variant: list[Path]) -> str:
    args = ['compare', '-a', *map(str, base), '-b', *map(str, variant)]
    assert report.main(args) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ('base', 'variant', 'expected'),
    [
        ([100.0, 102.0], [110.0, 112.0], 'faster'),
        ([100.0, 102.0], [90.0, 91.0], 'slower'),
        # 3 % better, but base against base already differs by 2 %: not above twice that
        ([100.0, 102.0], [104.0, 104.0], 'within spread'),
        ([100.0, 102.0], [98.0, 98.0], 'within spread'),
    ],
)
def test_a_change_counts_only_above_twice_the_base_spread(
    base: list[float], variant: list[float], expected: str
) -> None:
    assert report.verdict(base, variant) == expected


@pytest.mark.parametrize(
    ('base', 'variant'), [([100.0], [200.0, 201.0]), ([100.0, 101.0], [200.0])]
)
def test_one_leg_on_a_side_gives_no_verdict(base: list[float], variant: list[float]) -> None:
    assert report.verdict(base, variant) == 'no verdict'


def test_spread_is_the_largest_relative_difference_between_legs() -> None:
    assert report.spread([101.0, 100.0, 104.0]) == pytest.approx(0.04)
    assert report.spread([100.0]) is None


def test_legs_are_compared_by_their_medians(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [leg(tmp_path, f'a{i}', rate) for i, rate in enumerate([100.0, 101.0, 100.5])]
    variant = [leg(tmp_path, f'b{i}', rate) for i, rate in enumerate([120.0, 121.0, 500.0])]
    line = compare(capsys, base, variant).splitlines()[1].split()
    assert line[:5] == ['s|p|32', '100.5', '121.0', '1.20', '1.0']
    assert line[-1] == 'faster'


def test_a_leg_with_failed_photos_is_left_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [leg(tmp_path, 'a1', 100.0), leg(tmp_path, 'a2', 101.0)]
    variant = [leg(tmp_path, 'b1', 100.0), leg(tmp_path, 'b2', 900.0, failed=3)]
    out = compare(capsys, base, variant)
    assert '0/3' in out
    assert 'no verdict' in out


def test_one_run_a_side_prints_the_old_table_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = leg(tmp_path, 'a', 100.0), leg(tmp_path, 'b', 150.0)
    assert report.main(['compare', str(first), str(second)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:-1] == report.compare_table(report.read_rows(first), report.read_rows(second))
    assert out[-1] == 'one run a side: no verdict'


def test_compare_needs_both_sides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert report.main(['compare', str(leg(tmp_path, 'a', 1.0))]) == 1
    assert 'both sides' in capsys.readouterr().err


def pass_with_side_files(tmp_path: Path) -> Path:
    rows = tmp_path / 'photos_x.jsonl'
    row = {
        'label': 's|p|32', 'photos_per_s': 10.0, 'p50_ms': 1.0, 'p99_ms': 2.0, 'failed': 0,
        'host': {'load1_start': 1.0}, 'window_start_unix_ms': 2000, 'window_end_unix_ms': 4000,
    }  # fmt: skip
    rows.write_text(json.dumps(row) + '\n')
    side = tmp_path / 'photos_x.metrics'
    side.mkdir()
    # epoch seconds, power W, temperature, clock, utilisation; the first and last are outside the window
    (side / 's_p_32.card.csv').write_text(
        '1.0, 900.0, 40, 1800, 0\n2.5, 200.0, 60, 1800, 99\n3.5, 250.0, 61, 1800, 99\n'
        '3.6, [N/A], 61, 1800, 99\n9.0, 900.0, 40, 1800, 0\n'
    )
    threads = {
        'window_s': 2.0, 'cpu_wait_share': 0.25,
        'threads': [
            {'name': name, 'count': 1, 'running_s': run, 'waiting_s': 0.0, 'blocked_s': 2.0 - run,
             'running_share': run / 2, 'waiting_share': 0.0, 'blocked_share': 1 - run / 2}
            for name, run in (('decode', 1.5), ('track', 0.5))
        ],
    }  # fmt: skip
    (side / 's_p_32.threads.json').write_text(json.dumps(threads))
    return rows


@pytest.mark.parametrize('command', ['rows', 'markdown'])
def test_tables_gain_power_and_waiting_columns_from_the_side_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    assert report.main([command, str(pass_with_side_files(tmp_path))]) == 0
    head, *rest = capsys.readouterr().out.splitlines()
    assert 'power w' in head.lower()
    assert 'cpu wait %' in head.lower()
    assert '225.0' in rest[-1]
    assert '25.0' in rest[-1]


def test_tables_without_side_files_keep_their_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = pass_with_side_files(tmp_path)
    for file in (tmp_path / 'photos_x.metrics').iterdir():
        file.unlink()
    assert report.main(['rows', str(rows)]) == 0
    out = capsys.readouterr().out.lower()
    assert 'power' not in out
    assert 'cpu wait' not in out


def test_threads_prints_the_busiest_threads_of_one_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = pass_with_side_files(tmp_path)
    assert report.main(['threads', str(rows), 's_p_32', '--top', '1']) == 0
    out = capsys.readouterr().out
    assert 'decode' in out
    assert 'track' not in out


def answered(
    tmp_path: Path,
    name: str,
    photos: dict[int, str],
    *,
    unstable: tuple[int, ...] = (),
    list_sha: str = 'l1',
) -> Path:
    """One leg's row file with its answers file: list index to ``discrete`` digest."""
    path = tmp_path / f'{name}.jsonl'
    row = {
        'label': 's|p|32', 'photos_per_s': 100.0, 'p50_ms': 10.0, 'failed': 0,
        'list': {'sha256': list_sha}, 'answers': {'photos': len(photos)},
    }  # fmt: skip
    path.write_text(json.dumps(row) + '\n')
    side = tmp_path / f'{name}.metrics'
    side.mkdir()
    lines = [
        {
            'index': index,
            'discrete': digest,
            'all': f'{name}-{index}',
            'unstable': index in unstable,
        }
        for index, digest in photos.items()
    ]
    (side / 's_p_32.answers.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    return path


def answers_line(out: str) -> str:
    return out[out.index('answers') :].splitlines()[1]


def test_a_shared_photo_with_another_answer_says_the_answers_differ(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [answered(tmp_path, f'a{i}', {0: 'x', 1: 'y', 2: 'z'}) for i in (1, 2)]
    variant = [answered(tmp_path, f'b{i}', {1: 'y', 2: 'OTHER', 3: 'w'}) for i in (1, 2)]
    line = answers_line(compare(capsys, base, variant))
    assert line.startswith('s|p|32')
    assert 'shared 2, different 1, different inside A 0' in line
    assert line.endswith('answers differ')


def test_a_photo_that_also_differs_between_the_a_legs_is_counted_and_excused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [answered(tmp_path, 'a1', {0: 'x', 1: 'y'}), answered(tmp_path, 'a2', {0: 'x', 1: 'Y'})]
    variant = [answered(tmp_path, f'b{i}', {0: 'x', 1: 'q'}) for i in (1, 2)]
    line = answers_line(compare(capsys, base, variant))
    assert 'shared 2, different 1, different inside A 1' in line
    assert line.endswith('same answers')


@pytest.mark.parametrize(('in_a', 'expected'), [(True, 'same answers'), (False, 'answers differ')])
def test_an_unstable_photo_is_excused_only_when_a_is_unstable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], in_a: bool, expected: str
) -> None:
    # the reported digest is equal on both sides: only the flag says the photo was answered two ways
    base = answered(tmp_path, 'a', {0: 'x'}, unstable=(0,) if in_a else ())
    variant = answered(tmp_path, 'b', {0: 'x'}, unstable=() if in_a else (0,))
    assert report.main(['compare', str(base), str(variant)]) == 0
    out = capsys.readouterr().out
    assert answers_line(out).endswith(expected)
    assert out.splitlines()[-1] == 'one run a side: no verdict'


def no_overlap(tmp_path: Path) -> tuple[Path, Path]:
    return answered(tmp_path, 'a', {0: 'x'}), answered(tmp_path, 'b', {1: 'x'})


def other_list(tmp_path: Path) -> tuple[Path, Path]:
    return answered(tmp_path, 'a', {0: 'x'}), answered(tmp_path, 'b', {0: 'x'}, list_sha='l2')


def missing_file(tmp_path: Path) -> tuple[Path, Path]:
    first, second = answered(tmp_path, 'a', {0: 'x'}), answered(tmp_path, 'b', {0: 'x'})
    (tmp_path / 'b.metrics' / 's_p_32.answers.jsonl').unlink()
    return first, second


def cut_file(tmp_path: Path) -> tuple[Path, Path]:
    first, second = (
        answered(tmp_path, 'a', {0: 'x', 1: 'y'}),
        answered(tmp_path, 'b', {0: 'x', 1: 'y'}),
    )
    answers = tmp_path / 'b.metrics' / 's_p_32.answers.jsonl'
    answers.write_text(answers.read_text().splitlines()[0] + '\n')
    return first, second


@pytest.mark.parametrize(
    ('legs', 'why'),
    [
        (no_overlap, 'no photo was seen on both sides'),
        (other_list, 'different photo lists'),
        (missing_file, 'no answers file'),
        (cut_file, 'does not hold the row'),
    ],
)
def test_the_answers_are_refused_when_they_cannot_be_compared(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    legs: Callable[[Path], tuple[Path, Path]],
    why: str,
) -> None:
    first, second = legs(tmp_path)
    assert report.main(['compare', str(first), str(second)]) == 0
    line = answers_line(capsys.readouterr().out)
    assert 'no answers verdict' in line
    assert why in line
    assert 'same answers' not in line
