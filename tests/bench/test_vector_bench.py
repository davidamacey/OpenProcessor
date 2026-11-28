"""The pure parts of ``scripts/bench/final/vector_bench.py`` and its stack helper (no database)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.bench.final import vector_bench as vb, vector_bench_stack as stack
from scripts.bench.vectordb.vdb_lib import exact_topk


def _unit(rng: np.random.Generator, n: int, dim: int = 16) -> np.ndarray:
    v = rng.standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_chunked_truth_equals_the_one_pass_truth_under_a_mask() -> None:
    rng = np.random.default_rng(3)
    vectors, queries = _unit(rng, 1000), _unit(rng, 12)
    mask = rng.random(1000) < 0.3
    whole = exact_topk(vectors, queries, mask, 10)
    chunked = vb.exact_topk_chunked(vectors, queries, mask, 10, chunk=130)
    assert np.array_equal(chunked, whole)


def test_chunked_truth_pads_with_minus_one_when_the_mask_keeps_few_rows() -> None:
    rng = np.random.default_rng(4)
    vectors, queries = _unit(rng, 400), _unit(rng, 3)
    mask = np.zeros(400, dtype=bool)
    mask[[5, 390]] = True
    out = vb.exact_topk_chunked(vectors, queries, mask, 10, chunk=100)
    assert sorted(out[0][:2]) == [5, 390]
    assert (out[:, 2:] == -1).all()


def test_queries_are_unit_length_seeded_and_not_stored_rows() -> None:
    vectors = _unit(np.random.default_rng(5), 500)
    a, b = vb.make_queries(vectors, 20, seed=1), vb.make_queries(vectors, 20, seed=1)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert not any((vectors == q).all(axis=1).any() for q in a)


def test_search_grid_names_each_arms_own_setting() -> None:
    assert [g['ef_search'] for g in vb.search_grid('pgvector', None)] == [40, 160, 640]
    probes = [g['probes'] for g in vb.search_grid('vchord', [200])]
    assert probes == [6, 25, 100]
    assert [g['probes'] for g in vb.search_grid('vchord', [])] == [1]


def test_measure_cell_reads_recall_from_the_answers_and_latency_from_the_clock() -> None:
    queries = np.zeros((4, 2), dtype=np.float32)
    truth = np.tile(np.arange(10), (4, 1))
    ticks = iter(range(1000))
    answers = iter([list(range(10)), list(range(10))] + [list(range(5)) + [99] * 5] * 2)

    cell = vb.measure_cell(
        lambda _q: next(answers),
        queries,
        truth,
        repetitions=1,
        clock=lambda: float(next(ticks)) / 1000.0,
        warm_up=0,
    )
    assert cell['recall_at_10'] == pytest.approx(0.75)
    assert cell['p50_ms'] == pytest.approx(1.0)


def test_the_markdown_has_a_row_per_arm_and_per_cell() -> None:
    cell = {
        'filter': 'none',
        'setting': 'ef_search=40',
        'p50_ms': 1.0,
        'p95_ms': 2.0,
        'recall_at_10': 0.95,
    }
    arm = {
        'arm': 'pgvector',
        'load_s': 1,
        'index_build_s': 2,
        'filter_indexes_s': 3,
        'peak_memory_bytes': {'current': 2_000_000_000},
        'index_bytes': 1_000_000_000,
        'size_bytes': 3_000_000_000,
        'cells': [cell],
    }
    text = vb.markdown(
        {'mode': 'small', 'vectors': 100_000, 'dim': 1024, 'status': 'ok', 'arms': [arm]}
    )
    assert '| pgvector | 1 | 2 | 3 | 2.0 | 1.00 | 3.00 |' in text
    assert '| pgvector | none | ef_search=40 | 1.00 | 2.00 | 0.950 |' in text


def test_the_modes_are_small_and_ten_million_and_the_arms_are_the_two_engines() -> None:
    assert vb.MODES['small'].n == 100_000
    assert vb.MODES['full'].n == 10_000_000
    assert set(vb.ARMS) == {'pgvector', 'vchord'}
    assert vb.parse_args(['--mode', 'small', '--out-dir', 'x', '--data-dir', 'y']).arms == [
        'pgvector',
        'vchord',
    ]
    with pytest.raises(SystemExit):
        vb.parse_args(['--mode', 'small', '--out-dir', 'x', '--data-dir', 'y', '--arms', 'milvus'])


def test_the_vchord_arm_builds_a_vchordrq_index_with_lists_from_the_rows() -> None:
    adapter = vb.ARMS['vchord'].adapter(
        {'store': 'vchord', 'half': True, **vb.ARMS['vchord'].options}, '127.0.0.1:4707'
    )
    adapter.rows = 10_000_000
    sql = adapter.index_sql()
    assert 'USING vchordrq' in sql
    assert 'lists = [8192]' in sql


def test_a_report_of_a_failed_run_is_written_and_names_the_error(tmp_path: Path) -> None:
    result = {
        'mode': 'small',
        'vectors': 1,
        'dim': 2,
        'status': 'timeout',
        'error': 'wall-clock limit reached',
        'arms': [],
    }
    js, md = vb.write_report(result, tmp_path)
    assert js.name == 'vector_bench_small.json'
    assert 'timeout`: wall-clock limit reached' in md.read_text()


def test_an_unexpected_error_in_the_run_still_writes_a_failed_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(args: object, result: object) -> None:
        raise ModuleNotFoundError("No module named 'pgvector'")

    monkeypatch.setattr(vb, 'run_benchmark', broken)
    out_dir = tmp_path / 'out'
    argv = ['--mode', 'small', '--data-dir', str(tmp_path / 'data'), '--out-dir', str(out_dir)]
    with pytest.raises(ModuleNotFoundError):
        vb.main(argv)
    report = json.loads((out_dir / 'vector_bench_small.json').read_text())
    assert report['status'] == 'failed'
    assert "ModuleNotFoundError: No module named 'pgvector'" in report['error']
    assert (out_dir / 'vector_bench_small.md').exists()


def test_a_folder_on_the_root_device_is_refused_and_another_device_is_not(tmp_path: Path) -> None:
    assert stack.on_root_disk(Path('/'))
    assert stack.on_root_disk(Path('/no/such/folder/yet'))  # judged by its nearest parent
    assert not stack.on_root_disk(Path('/proc/new'))  # procfs is its own device
    assert stack.on_root_disk(tmp_path, root=tmp_path)
