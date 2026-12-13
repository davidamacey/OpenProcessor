"""The run report of plan 18: sample rules, the overhead-corrected verdict, p99 ranges, noisy rule, cache regime, the sampler."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import library_bench_budgets as lib
from scripts.bench.sqlaudit import pg_sampler as sam, run_report as rr
from src.db.queries.library_filter import summary_buckets_sql
from src.db.repos.memory_surfaced import PICKS_OF_DAYS_SQL


if TYPE_CHECKING:
    from pathlib import Path

HEADER = 'Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,50%,95%,99%\n'


def _csv(
    tmp_path: Path,
    rows: list[tuple[str, str, int, float, float, float]]
    | list[tuple[str, str, int, int, int, int]],
) -> Path:
    body = ''.join(
        f'{t},{n},{c},0,{p50},{p50},1,9,1,1,0,{p50},{p95},{p99}\n'
        for t, n, c, p50, p95, p99 in rows
    )
    path = tmp_path / 'locust_stats.csv'
    path.write_text(HEADER + body + 'Aggregated,,1,0,1,1,1,1,1,1,0,1,1,1\n')
    return path


def test_sample_counts_gate_the_percentiles() -> None:
    assert rr.sample_rule(300) == {'p95': 'ok', 'p99': 'ok'}
    assert rr.sample_rule(299) == {'p95': 'ok', 'p99': 'too few samples'}
    assert rr.sample_rule(99) == {'p95': 'too few samples', 'p99': 'too few samples'}


def test_verdict_subtracts_the_live_overhead_and_applies_the_class(tmp_path: Path) -> None:
    rows = [
        ('GET', '/live', 2000, 3, 10, 12),
        ('GET', '/page', 2000, 100, 205, 400),  # 195 after the overhead: within class B (200)
        ('GET', '/slow', 2000, 100, 215, 400),  # 205: over
        ('GET', '/few', 150, 100, 900, 900),  # p99 too few samples
    ]
    classes = {f'GET {n}': {'class': 'B'} for n in ('/page', '/slow', '/few')}
    out = {r['route']: r for r in rr.route_rows(rr.read_locust(_csv(tmp_path, rows)), classes)}
    assert out['GET /page']['verdict'] == 'pass'
    assert out['GET /slow']['verdict'] == 'over'
    assert out['GET /few']['p99_ms'] == 'too few samples'
    assert rr.worst_of([[out['GET /page']], [out['GET /slow']]])['GET /slow'] == 'over'


def test_library_row_budget_is_stricter_than_the_class(tmp_path: Path) -> None:
    rows = [('GET', '/live', 2000, 1, 0, 0), ('GET', '/tl', 2000, 1, 150, 200)]
    classes = {'GET /tl': {'class': 'B', 'library_row': 'timeline photos'}}
    (row,) = [
        r
        for r in rr.route_rows(rr.read_locust(_csv(tmp_path, rows)), classes)
        if r['route'] == 'GET /tl'
    ]
    assert row['verdict'] == 'over'
    assert any('timeline photos' in b for b in row['broken'])


def test_a_server_p99_is_a_bucket_range() -> None:
    prom = (
        '# TYPE h histogram\n'
        'h_bucket{le="0.005"} 10\nh_bucket{le="0.03"} 90\nh_bucket{le="0.1"} 995\nh_bucket{le="+Inf"} 1000\n'
        'h_sum 5\nh_count 1000\n'
    )
    assert rr.histogram_ranges(prom) == {'h{}': [0.03, 0.1]}


def test_counter_growth_between_scrapes() -> None:
    a = '# TYPE c counter\nc_total{x="1"} 5\n'
    b = '# TYPE c counter\nc_total{x="1"} 12\n'
    assert rr.counter_deltas(a, b) == {'c_total{"x": "1"}': 7.0}


def test_noisy_when_load_exceeds_the_cores_once() -> None:
    assert not rr.noisy([{'load1': 15.9, 'cores': 16}])
    assert rr.noisy([{'load1': 3, 'cores': 16}, {'load1': 16.5, 'cores': 16}])


@pytest.mark.parametrize(
    ('hit', 'read', 'regime'), [(995, 5, 'warm'), (95, 5, 'partly warm'), (50, 50, 'cold')]
)
def test_cache_regime_from_hit_ratio(hit: int, read: int, regime: str) -> None:
    delta = {
        'pg_statio_user_tables': [
            {'key': ['photos'], 'delta': {'heap_blks_hit': hit, 'heap_blks_read': read}}
        ]
    }
    assert rr.cache_regime(delta)['regime'] == regime
    assert rr.cache_regime({})['regime'] == 'unknown'


def test_auto_explain_log_gives_seq_scans() -> None:
    plan = {
        'Query Text': 'select 1',
        'Plan': {
            'Node Type': 'Nested Loop',
            'Plans': [{'Node Type': 'Seq Scan', 'Relation Name': 'photos'}],
        },
    }
    log = f'2026 LOG:  duration: 25.5 ms  plan:\n{json.dumps(plan, indent=2)}\n2026 LOG: other\n'
    (found,) = rr.parse_auto_explain(log)
    assert found['seq_scans'] == ['photos']
    assert found['duration_ms'] == 25.5


def test_build_marks_an_eviction_incomplete(tmp_path: Path) -> None:
    _csv(tmp_path, [('GET', '/live', 400, 1, 2, 3)])
    (tmp_path / 'pgss.json').write_text(json.dumps({'dealloc': 3, 'statements': {}}))
    report = rr.build('r', tmp_path, dealloc_before=0)
    assert report['incomplete']
    assert report['noisy'] is False
    assert report['label'] == 'replica'


class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _Activity:
    def __init__(self, ages: list[float]) -> None:
        self.ages = ages

    def execute(self, query: str) -> _Cursor:
        return _Cursor(
            [
                ('active', 'IO', 'op-api', 0.0),
                ('idle in transaction', None, 'op-api', self.ages.pop(0)),
            ]
        )


def test_sampler_is_bounded_and_summarises() -> None:
    clock = iter(range(100))
    samples = sam.run(
        _Activity([0.5, 2.0, 1.0, 0.1]), 3, clock=lambda: float(next(clock)), sleep=lambda _s: None
    )
    assert 1 <= len(samples) <= 4
    summary = sam.summarise(samples)
    assert summary['idle_in_transaction_max_age_s'] >= 0.5
    assert summary['peak_backends_by_application'] == {'op-api': 2}
    with pytest.raises(ValueError, match='--seconds'):
        sam.run(_Activity([]), 0)


def test_delta_keeps_only_grown_counters() -> None:
    before = {'t': {('a',): {'x': 1.0, 'y': 5.0}}}
    after = {'t': {('a',): {'x': 4.0, 'y': 5.0}, ('b',): {'x': 2.0}}}
    assert sam.delta(before, after) == {
        't': [{'key': ['a'], 'delta': {'x': 3.0}}, {'key': ['b'], 'delta': {'x': 2.0}}]
    }


def test_budget_rows_run_the_repository_statements() -> None:
    by_name = {b.name: b for b in lib.BUDGETS}
    assert by_name['timeline_buckets'].statement == summary_buckets_sql('vis')
    assert by_name['timeline_buckets'].binds({'p': 'x'})['sum_project'] == 'x'
    assert by_name['today'].statement == PICKS_OF_DAYS_SQL.text
    days = by_name['today'].binds({'p': 'x'})['days']
    assert days[0] - days[1] == dt.timedelta(days=1)
