"""trt_arm: arguments, the row schema and the median rule, with the TensorRT and torch imports stubbed."""

from __future__ import annotations

import hashlib
import json
import sys
from typing import TYPE_CHECKING

import pytest

from scripts.research.detector_speed import trt_arm


if TYPE_CHECKING:
    from pathlib import Path


class FakeSession:
    device = 'NVIDIA RTX A6000'
    trt_version = '10.99.0'

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []

    def time_graph(self, batch: int, iters: int, warmup: int) -> list[float]:
        self.calls.append((batch, iters, warmup))
        return [float(batch) * 2 + (i % 3) for i in range(iters)]


class FakeBackend:
    def __init__(self) -> None:
        self.session = FakeSession()

    def open(self, plan: Path) -> FakeSession:
        return self.session


def _plan(tmp_path: Path) -> Path:
    p = tmp_path / 'm.plan'
    p.write_bytes(b'plan-bytes')
    return p


def test_defaults_are_the_plan_batches_and_median_of_50() -> None:
    args = trt_arm.parse_args(['--plan', 'x.plan', '--model', 'yolo26s', '--precision', 'fp16'])
    assert args.batches == [1, 8, 16, 32, 64]
    assert args.iters == 50
    assert args.warmup >= 10


def test_rows_have_the_schema_and_the_median_and_per_image_time(tmp_path: Path) -> None:
    be = FakeBackend()
    rows = trt_arm.measure(
        _plan(tmp_path), 'yolo26s', 'fp16', [1, 8], iters=5, warmup=3, backend=be
    )
    assert [r['batch'] for r in rows] == [1, 8]
    r = rows[1]
    assert set(r) == {
        'arm',
        'model',
        'precision',
        'plan',
        'plan_sha256',
        'trt_version',
        'device',
        'method',
        'batch',
        'iters',
        'warmup',
        'median_ms',
        'min_ms',
        'max_ms',
        'ms_per_image',
    }
    assert r['arm'] == 'tensorrt'
    assert r['method'] == 'cuda_graph_device_input'
    assert r['plan_sha256'] == hashlib.sha256(b'plan-bytes').hexdigest()
    assert r['median_ms'] == 17.0  # 16, 17, 18, 16, 17
    assert r['ms_per_image'] == pytest.approx(17.0 / 8)
    assert r['trt_version'] == '10.99.0'
    assert be.session.calls == [(1, 5, 3), (8, 5, 3)]


def test_main_writes_one_json_line_per_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trt_arm, 'real_backend', FakeBackend)
    out = tmp_path / 'rows.jsonl'
    code = trt_arm.main(
        [
            '--plan',
            str(_plan(tmp_path)),
            '--model',
            'm',
            '--precision',
            'fp16',
            '--batches',
            '1',
            '32',
            '--iters',
            '4',
            '--out',
            str(out),
        ]
    )
    assert code == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r['batch'] for r in rows] == [1, 32]


def test_a_missing_plan_is_refused_before_any_import(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match='no such plan'):
        trt_arm.main(['--plan', str(tmp_path / 'no.plan'), '--model', 'm', '--precision', 'fp16'])


def test_missing_tensorrt_gives_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'tensorrt', None)
    with pytest.raises(SystemExit, match='export image'):
        trt_arm.real_backend()


def test_zero_iterations_are_refused() -> None:
    with pytest.raises(SystemExit):
        trt_arm.parse_args(['--plan', 'x', '--model', 'm', '--precision', 'fp16', '--iters', '0'])
