"""The real-vector bench of the product's index (scripts/bench/vectordb/vchord_product.py): its pure parts.

The run itself needs a server of the product image and real vectors (the wave runs it); here the parts that
decide what it reports: the held-out queries, the filter groups, the bars and the tuned probes share, and that
the vchordrq arm builds and searches with the product's own spec, options and scan settings.
"""

from __future__ import annotations

import numpy as np
import pytest
from psycopg import Connection

from scripts.bench.vectordb import vchord_product as bench
from src.domain.embedding_spaces import VectorIndexSpec
from src.services.vector_index import paths
from tests._fake_args import fake_as


def _row(arm: str, percent: float, recall: float, p95: float, fraction: float = 0.0) -> bench.Row:
    return bench.Row('pe', arm, fraction, str(percent), recall, p95 / 2, p95)


def test_the_last_rows_are_held_out_as_queries() -> None:
    vectors = np.arange(20, dtype=np.float32).reshape(10, 2)
    data, queries = bench.split_queries(vectors, 3)
    assert data.shape == (7, 2)
    assert queries.tolist() == vectors[-3:].tolist()
    with pytest.raises(ValueError, match='queries'):
        bench.split_queries(vectors, 10)


def test_a_filter_group_keeps_about_its_share_of_the_rows_the_same_way_each_run() -> None:
    groups = bench.groups_for(100_000, 0.03)
    assert 0.025 < groups.mean() < 0.035
    assert np.array_equal(groups, bench.groups_for(100_000, 0.03))


def test_the_tuned_share_is_the_smallest_that_meets_recall_and_latency_everywhere() -> None:
    hnsw = [_row('hnsw', 0.0, 0.990, 10.0), _row('hnsw', 0.0, 0.997, 30.0, fraction=0.0026)]
    rq = [
        _row('vchordrq', 3.0, 0.94, 4.0),  # recall under 0.95
        _row('vchordrq', 3.0, 0.97, 20.0, fraction=0.0026),
        _row('vchordrq', 6.25, 0.989, 6.0),  # within 0.005 of HNSW
        _row('vchordrq', 6.25, 0.993, 25.0, fraction=0.0026),
        _row('vchordrq', 12.5, 0.996, 9.0),
        _row('vchordrq', 12.5, 0.998, 35.0, fraction=0.0026),  # slower than HNSW
    ]
    assert bench.tuned_probes_percent(rq, hnsw) == 6.25
    assert bench.tuned_probes_percent([r for r in rq if r.setting == '12.5'], hnsw) is None


def test_the_build_bars_are_three_times_faster_and_half_the_size() -> None:
    builds = {
        'hnsw': {'build_s': 300.0, 'index_bytes': 2.6e9},
        'vchordrq': {'build_s': 90.0, 'index_bytes': 0.2e9},
    }
    assert bench.build_verdicts(builds) == {'build_3x_faster': True, 'index_half_the_size': True}
    builds['vchordrq'] = {'build_s': 120.0, 'index_bytes': 1.5e9}
    assert bench.build_verdicts(builds) == {'build_3x_faster': False, 'index_half_the_size': False}


def test_the_vchordrq_arm_runs_the_products_scan_settings() -> None:
    plain = bench._settings_sql('vchordrq', 12.5, 0.0, lists=1024, rows=1_000_000)
    expected = paths.scan_settings(
        paths.SearchPath.PLAIN, bench.K, kept=1_000_000, lists=1024, percent=12.5
    )
    assert plain[0] == f"SET vchordrq.probes = '{expected.probes}'"
    assert plain[2] == 'SET vchordrq.prefilter = off'
    narrow = bench._settings_sql('vchordrq', 12.5, 0.0026, lists=1024, rows=1_000_000)
    assert narrow[2] == 'SET vchordrq.prefilter = on'
    hnsw = bench._settings_sql('hnsw', 0.0, 0.0026, lists=1, rows=1_000_000)
    assert "SET hnsw.iterative_scan = 'relaxed_order'" in hnsw


def test_the_vchordrq_build_is_the_products_spec_sized_for_the_rows() -> None:
    class _Conn:
        def __init__(self) -> None:
            self.sql: list[str] = []

        def execute(self, sql: str) -> _Conn:
            self.sql.append(sql)
            return self

        def fetchone(self) -> tuple[int]:
            return (1234,)

    conn = _Conn()
    built = bench._build(fake_as(Connection, conn), 'vchordrq', rows=1_000_000, dim=1024)
    assert built['spec'] == VectorIndexSpec().sized(rows=1_000_000, dim=1024).model_dump()
    assert 'lists = [1024]' in conn.sql[1]
    assert built['index_bytes'] == 1234.0


def test_text_queries_must_be_a_non_empty_matrix() -> None:
    assert bench.check_text_queries(np.ones((3, 4), dtype=np.float16)).dtype == np.float32
    for bad in (np.ones(4), np.ones((0, 4))):
        with pytest.raises(ValueError, match='text queries'):
            bench.check_text_queries(bad)


def test_the_tuned_share_is_chosen_per_query_kind() -> None:
    def cell(arm: str, kind: str, percent: float, recall: float, p95: float) -> bench.Row:
        return bench.Row('pe', arm, 0.0, str(percent), recall, p95 / 2, p95, kind)

    hnsw = [cell('hnsw', 'image', 0.0, 0.99, 10.0), cell('hnsw', 'text', 0.0, 0.98, 10.0)]
    rq = [
        cell('vchordrq', 'image', 6.25, 0.99, 5.0),
        cell('vchordrq', 'image', 12.5, 0.995, 6.0),
        cell('vchordrq', 'text', 6.25, 0.93, 5.0),  # text needs more lists read
        cell('vchordrq', 'text', 12.5, 0.975, 6.0),
    ]
    assert bench.tuned_probes_percent(rq, hnsw, 'image') == 6.25
    assert bench.tuned_probes_percent(rq, hnsw, 'text') == 12.5
    assert bench.tuned_probes_percent(rq, hnsw) == 12.5
    body, markdown = bench.report(
        {'pe': {'rows': 1, 'dim': 2, 'builds': _builds(), 'cells': rq + hnsw}}
    )
    assert body['tuned_probes_percent_by_kind'] == {'image': 6.25, 'text': 12.5}
    assert 'Tuned for text queries: 12.5' in markdown


def _builds() -> dict[str, dict[str, float]]:
    return {
        'hnsw': {'build_s': 300.0, 'index_bytes': 2.6e9},
        'vchordrq': {'build_s': 90.0, 'index_bytes': 0.2e9},
    }
