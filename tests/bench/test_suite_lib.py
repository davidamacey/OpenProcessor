"""Tests for scripts/bench/suite_lib.py: the arithmetic behind every baseline number."""

from __future__ import annotations

import pytest

from scripts.bench import suite_lib as s


def test_summarize_median_and_spread() -> None:
    out = s.summarize([10.0, 12.0, 11.0])
    assert out['median'] == 11.0
    assert out['spread_pct'] == pytest.approx(2 / 11 * 100)
    assert s.summarize([]) == {'n': 0}


def test_summarize_runs_handles_missing_keys() -> None:
    out = s.summarize_runs([{'a': 1.0, 'b': 2.0}, {'a': 3.0}])
    assert out['a']['median'] == 2.0
    assert out['b']['n'] == 1


def _series(model: str, inf: float, exe: float, queue_s: float, compute_s: float) -> dict:
    """The engine's counters as ``parse_prometheus`` keys them."""
    labels = f'{{model={model}}}'
    return {
        f'op_frame_engine_model_inference_count_total{labels}': inf,
        f'op_frame_engine_model_exec_count_total{labels}': exe,
        f'op_frame_engine_model_queue_seconds_total{labels}': queue_s,
        f'op_frame_engine_model_compute_seconds_total{labels}': compute_s,
        f'op_frame_engine_model_device_bytes{labels}': 9.0,
    }


def test_engine_delta_is_per_batch_and_per_call() -> None:
    before = s.parse_engine_stats(_series('m', 100, 50, 1.0, 2.0))
    after = s.parse_engine_stats(_series('m', 300, 90, 9.0, 2.4))
    d = s.engine_stats_delta(before, after)['m']
    assert d['inferences'] == 200
    assert d['executions'] == 40
    assert d['mean_batch'] == 5.0
    assert d['queue_ms_per_request'] == pytest.approx(8000.0 / 200)
    assert d['exec_infer_ms'] == pytest.approx(400.0 / 40)


def test_engine_delta_drops_idle_models() -> None:
    snap = s.parse_engine_stats(_series('m', 5, 5, 0.0, 0.1))
    assert s.engine_stats_delta(snap, snap) == {}


def test_engine_stats_ignore_other_series_and_keep_models_apart() -> None:
    both = {**_series('a', 1, 1, 0.0, 0.0), **_series('b', 2, 1, 0.0, 0.0)}
    both['op_frame_engine_stage_seconds_total{stage=decode}'] = 3.0
    assert sorted(s.parse_engine_stats(both)) == ['a', 'b']


PMON = """# gpu pid type sm mem enc dec jpg ofa fb ccpm command
# Idx # C/G % % % % % % MB MB name
    0       10     C     40      -      -      -      -      -   100      0    op-frame-engine
    0       11     C     25      -      -      -      -      -   100      0    op-frame-engine
    0       12     G      -      -      -      -      -      -     4      0    Xorg
    1       13     C     90      -      -      -      -      -   100      0    python3
"""


def test_pmon_parse_and_foreign_attribution() -> None:
    assert s.parse_pmon(PMON, '0') == {10: 40.0, 11: 25.0}
    out = s.foreign_gpu_summary([{10: 40.0, 11: 25.0}, {10: 10.0}], own_pids={10})
    assert out['foreign_sm_peak_pct'] == 25.0
    assert out['foreign_active_share'] == 0.5
    assert out['own_sm_mean_pct'] == 25.0
    assert s.foreign_gpu_summary([], set()) == {}
