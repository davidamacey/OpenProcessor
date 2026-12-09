"""Tests for scripts/bench/ingest_sweep_lib.py: the arithmetic behind the ingest sweep tables."""

from __future__ import annotations

import pytest

from scripts.bench import ingest_sweep_lib as w


def test_parse_points() -> None:
    assert w.parse_points('32x4,8x16') == [(32, 4), (8, 16)]
    with pytest.raises(ValueError, match='<batch>x<concurrency>'):
        w.parse_points('32')


def test_host_busy_pct_counts_idle_and_iowait_as_not_busy() -> None:
    before = w.parse_proc_stat('cpu  100 0 100 700 100 0 0 0 0 0\n')
    after = w.parse_proc_stat('cpu  200 0 200 800 100 0 0 0 0 0\n')
    assert before == (200, 1000)
    assert w.host_busy_pct(before, after) == pytest.approx(200 / 300 * 100)
    assert w.host_busy_pct(before, before) == 0.0


def test_engine_gpu_busy_is_execution_time_over_wall() -> None:
    delta = {
        'pe': {'exec_infer_ms': 100.0, 'executions': 50},
        'det': {'exec_infer_ms': 40.0, 'executions': 25},
    }
    out = w.engine_gpu_busy(delta, wall_s=10.0)
    assert out['busy_pe'] == pytest.approx(0.5)
    assert out['busy_det'] == pytest.approx(0.1)
    assert out['busy_total'] == pytest.approx(0.6)


def test_parse_clock_line_and_summary() -> None:
    row = w.parse_clock_line('2, 1650, 281.5, 0x0000000000000004')
    assert row == {'gpu': 2.0, 'sm_mhz': 1650.0, 'power_w': 281.5, 'throttled': 1.0}
    idle = w.parse_clock_line('0, 210, 20.1, 0x0000000000000001')
    assert idle is not None
    assert idle['throttled'] == 0.0
    assert w.parse_clock_line('garbage') is None
    summary = w.clock_summary([row, idle])
    assert summary['sm_mhz_min'] == 210.0
    assert summary['throttled_share'] == 0.5


def test_aggregate_collapsed_buckets_and_inclusive_share() -> None:
    lines = [
        'main (a.py:1);handler (b.py:2);resize (cv2:0) 6',
        'main (a.py:1);handler (b.py:2);send (grpc/_client.py:9) 3',
        'main (a.py:1);wait (asyncio/base_events.py:5) 1',
        'bad line without a count',
    ]
    out = w.aggregate_collapsed(lines)
    assert out['samples'] == 10
    assert out['leaf_bucket_share']['image_decode_encode'] == pytest.approx(0.6)
    assert out['leaf_bucket_share']['engine_client_grpc'] == pytest.approx(0.3)
    assert out['leaf_bucket_share']['event_loop_wait'] == pytest.approx(0.1)
    inclusive = dict(out['top_inclusive'])
    assert inclusive['handler (b.py:2)'] == pytest.approx(0.9)
    assert inclusive['main (a.py:1)'] == pytest.approx(1.0)


def test_aggregate_collapsed_empty() -> None:
    assert w.aggregate_collapsed([])['samples'] == 0
