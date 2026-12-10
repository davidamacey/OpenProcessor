"""report: the publishable and private split by row kind, noise rule, and the not-equal-work gate."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.research.bench3 import paths, report


if TYPE_CHECKING:
    from pathlib import Path


def _stack(values: list[float], private: bool = False, void: str | None = None) -> dict:
    return {
        'values': values,
        'mean': sum(values) / len(values),
        'spread': 0.0,
        'void': void,
        'private': private,
    }


def _summary() -> dict:
    return {
        'date': 'd',
        'gpu_index': 0,
        'evidence': {'driver': 'x'},
        'rows': {
            'photo': {
                'kind': 'photo',
                'level': 'L1',
                'unit': 'images/s',
                'stacks': {
                    'A': _stack([100.0, 101.0, 99.0, 100.0]),
                    'B': _stack([200.0, 201.0, 199.0, 200.0]),
                    'C': _stack([400.0, 401.0, 399.0, 400.0]),
                },
            },
            'video': {
                'kind': 'video',
                'level': 'L4',
                'unit': 'video hours per wall hour',
                'stacks': {
                    'B': _stack([50.0, 50.0, 51.0, 49.0], private=True),
                    'C': _stack([80.0, 81.0, 79.0, 80.0]),
                },
            },
        },
    }


def test_photo_row_is_publishable_with_all_three_stacks_and_ratios() -> None:
    pub, _ = report.split(_summary(), {})
    row = pub['rows']['photo']
    assert set(row['stacks']) == {'A', 'B', 'C'}
    assert row['comparisons']['C-A']['ratio'] == pytest.approx(4.0)
    assert row['comparisons']['C-A']['beyond_noise'] is True


def test_deepstream_figures_never_reach_the_publishable_side() -> None:
    pub, priv = report.split(_summary(), {})
    text = json.dumps(pub)
    assert '"B"' not in json.dumps(pub['rows']['video']['stacks'])
    assert 'C-B' not in pub['rows']['video']['comparisons']
    assert '50.0' not in text
    assert pub['rows']['video']['withheld'] == 1
    assert 'C-B' in priv['rows']['video']['comparisons']
    assert priv['rows']['video']['stacks']['B']['values'][0] == 50.0


def test_c_alone_video_stays_publishable() -> None:
    pub, _ = report.split(_summary(), {})
    assert pub['rows']['video']['stacks']['C']['mean'] == pytest.approx(80.0)


def test_a_stack_that_is_not_equal_work_gets_no_ratio() -> None:
    pub, _ = report.split(_summary(), {'not_equal_work': ['A']})
    cmp_ = pub['rows']['photo']['comparisons']['C-A']
    assert cmp_['status'] == 'not equal work'
    assert 'ratio' not in cmp_
    assert pub['rows']['photo']['comparisons']['C-B']['ratio'] == pytest.approx(2.0)


def test_a_void_stack_is_not_compared() -> None:
    s = _summary()
    s['rows']['photo']['stacks']['A'] = _stack(
        [100.0, 150.0, 99.0, 100.0], void='spread 51% is above 10%'
    )
    pub, _ = report.split(s, {})
    assert pub['rows']['photo']['comparisons']['C-A']['status'] == 'void'


def test_a_gap_inside_the_noise_is_not_a_difference() -> None:
    s = _summary()
    s['rows']['photo']['stacks']['B'] = _stack([100.5, 101.5, 99.5, 100.5])
    pub, _ = report.split(s, {})
    assert pub['rows']['photo']['comparisons']['B-A']['beyond_noise'] is False


def test_write_outputs_refuses_a_tracked_looking_path(tmp_path: Path) -> None:
    with pytest.raises(paths.NotPrivatePathError):
        report.write_outputs(_summary(), {}, tmp_path / 'docs')


def test_write_outputs_writes_both_files(tmp_path: Path) -> None:
    out = tmp_path / 'artifacts_local' / 'b'
    report.write_outputs(_summary(), {}, out)
    assert (out / 'publishable.json').exists()
    assert (out / 'private.json').exists()
    assert '50.0' not in (out / 'publishable.json').read_text()
