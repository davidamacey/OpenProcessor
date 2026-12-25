"""scripts/bench/engine_speed/report.py: the judged comparison of repeated passes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.bench.engine_speed import report


if TYPE_CHECKING:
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
