"""Latency percentiles and probes, and the bars comparison of the footprint harness."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.bench.footprint import gate, latency


if TYPE_CHECKING:
    from pathlib import Path


def test_summarize_ms_percentiles() -> None:
    s = latency.summarize_ms([float(i) for i in range(1, 101)])
    assert s['n'] == 100
    assert s['p50_ms'] == pytest.approx(50.5)
    assert s['p95_ms'] == pytest.approx(95.05)
    assert s['p99_ms'] == pytest.approx(99.01)
    assert s['max_ms'] == 100.0
    assert latency.summarize_ms([])['p95_ms'] == 0.0


def test_busiest_bucket_is_the_month_with_most_photos() -> None:
    answer = {'buckets': [{'key': '2019-05', 'count': 3}, {'key': '2019-06', 'count': 412}]}
    assert latency.busiest_bucket(answer) == '2019-06'
    with pytest.raises(ValueError, match='no dated photos'):
        latency.busiest_bucket({'buckets': []})


def test_route_urls_name_the_three_probed_routes() -> None:
    urls = latency.route_urls('http://h/curation/projects/p', '2019-06', 'a dog')
    assert urls[latency.PHOTOS].startswith('http://h/curation/projects/p/library/timeline/photos?')
    assert 'bucket=2019-06' in urls[latency.PHOTOS]
    assert 'q=a+dog' in urls[latency.SEARCH]
    assert urls[latency.PEOPLE].startswith('http://h/curation/projects/p/library/people?')


def test_probe_leaves_failed_answers_out_of_the_percentiles() -> None:
    answers = iter([(200, 0.1), (500, 0.001), (200, 0.3), (0, 0.0)])
    out = latency.probe({'r': 'http://x/r'}, lambda _url: next(answers), 4)
    assert out['r']['failed'] == 2
    assert out['r']['n'] == 2
    assert out['r']['max_ms'] == pytest.approx(300.0)


def _bars(tmp_path: Path) -> Path:
    f = tmp_path / 'bars.tsv'
    f.write_text(
        '# comment\n'
        'footprint\tlayout\tcard\tmetric\top\tvalue\tstatus\n'
        'small\thome\t-\tstack_peak_gib\tle\t10\tproposed\n'
        'small\thome\t8\tphotos_per_min\tge\t40\tproposed\n'
        'small\thome\t12\tphotos_per_min\tge\t60\tproposed\n'
        'small\t-\t-\tsearch_p95_ms\tle\t0\treport\n'
        'tiny\thome\t-\tstack_peak_gib\tle\t6\tproposed\n'
    )
    return f


def test_check_passes_and_fails_by_the_operator_and_the_card(tmp_path: Path) -> None:
    bars = gate.load_bars(_bars(tmp_path))
    result = {'stack_peak_gib': 9.5, 'photos_per_min': 45.0, 'search_p95_ms': 9999}
    verdicts = {
        (v.bar.metric, v.bar.card): v.ok for v in gate.check(bars, result, 'small', '8', 'home')
    }
    assert verdicts == {
        ('stack_peak_gib', '-'): True,
        ('photos_per_min', '8'): True,
        ('search_p95_ms', '-'): True,
    }
    slow = {
        k: v.ok
        for k, v in ((v.bar.card, v) for v in gate.check(bars, result, 'small', '12', 'home'))
    }
    assert slow['12'] is False


def test_a_missing_metric_fails_a_bar_and_never_a_report_row(tmp_path: Path) -> None:
    bars = gate.load_bars(_bars(tmp_path))
    ok = {v.bar.metric: v.ok for v in gate.check(bars, {}, 'small', '8', 'home')}
    assert ok == {'stack_peak_gib': False, 'photos_per_min': False, 'search_p95_ms': True}


def test_main_exit_code_follows_the_verdicts(tmp_path: Path) -> None:
    bars = _bars(tmp_path)
    res = tmp_path / 'r.json'
    res.write_text('{"stack_peak_gib": 11}')
    assert (
        gate.main([str(res), '--footprint', 'small', '--layout', 'home', '--bars', str(bars)]) == 1
    )
    res.write_text('{"stack_peak_gib": 9}')
    assert (
        gate.main([str(res), '--footprint', 'small', '--layout', 'home', '--bars', str(bars)]) == 0
    )


def test_load_bars_refuses_a_bad_header_or_operator(tmp_path: Path) -> None:
    f = tmp_path / 'b.tsv'
    f.write_text('a\tb\n')
    with pytest.raises(ValueError, match='header'):
        gate.load_bars(f)
    f.write_text(
        'footprint\tlayout\tcard\tmetric\top\tvalue\tstatus\nsmall\thome\t-\tm\teq\t1\tproposed\n'
    )
    with pytest.raises(ValueError, match='bad row'):
        gate.load_bars(f)


def test_the_committed_bars_load_and_every_row_is_marked() -> None:
    bars = gate.load_bars()
    assert bars
    assert {b.status for b in bars} <= {'proposed', 'report'}
    assert {b.footprint for b in bars} == {'tiny', 'small', 'standard'}


def test_a_bar_of_one_layout_does_not_apply_to_the_other(tmp_path: Path) -> None:
    f = tmp_path / 'b.tsv'
    f.write_text(
        'footprint\tlayout\tcard\tmetric\top\tvalue\tstatus\n'
        'standard\thome\t-\talways_on_containers\tle\t8\tproposed\n'
        'standard\tscale\t-\talways_on_containers\tle\t19\tproposed\n'
    )
    bars = gate.load_bars(f)
    result = {'always_on_containers': 12}
    assert [v.ok for v in gate.check(bars, result, 'standard', '-', 'home')] == [False]
    assert [v.ok for v in gate.check(bars, result, 'standard', '-', 'scale')] == [True]


def test_the_committed_bars_count_eight_containers_on_home_and_nineteen_on_scale() -> None:
    bars = {
        (b.footprint, b.layout): b.value
        for b in gate.load_bars()
        if b.metric == 'always_on_containers'
    }
    assert {bars[(fp, 'home')] for fp in ('tiny', 'small', 'standard')} == {8.0}
    assert bars[('standard', 'scale')] == 19.0
    assert ('tiny', 'scale') not in bars
    assert {b.layout for b in gate.load_bars()} <= {'home', 'scale', '-'}
