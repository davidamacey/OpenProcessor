"""trt_arm: arguments, the row schema, the precision and input checks, with the TensorRT and torch imports stubbed."""

from __future__ import annotations

import hashlib
import json
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.research.detector_speed import trt_arm


if TYPE_CHECKING:
    from pathlib import Path


class FakeSession:
    device = 'NVIDIA RTX A6000'
    trt_version = '10.99.0'

    def __init__(self, facts: trt_arm.EngineFacts | None = None) -> None:
        self.facts = facts or trt_arm.EngineFacts(
            '00000000:03:00.0', {'fp16': 40, 'fp32': 2}, False
        )
        self.calls: list[tuple[int, int, int, bool]] = []

    def time_graph(
        self, batch: int, iters: int, warmup: int, inputs: dict[str, Any] | None
    ) -> list[float]:
        self.calls.append((batch, iters, warmup, inputs is not None))
        return [float(batch) * 2 + (i % 3) for i in range(iters)]


class FakeBackend:
    def __init__(self, facts: trt_arm.EngineFacts | None = None) -> None:
        self.session = FakeSession(facts)

    def open(self, plan: Path) -> FakeSession:
        return self.session


def _plan(tmp_path: Path) -> Path:
    p = tmp_path / 'm.plan'
    p.write_bytes(b'plan-bytes')
    return p


def _measure(tmp_path: Path, backend: FakeBackend | None = None, **kw: Any) -> list[dict[str, Any]]:
    be = backend or FakeBackend()
    return trt_arm.measure(
        _plan(tmp_path), 'yolo26s', kw.pop('precision', 'fp16'), [1, 8], 5, 3, be, **kw
    )


def test_defaults_are_the_plan_batches_and_median_of_50() -> None:
    args = trt_arm.parse_args(['--plan', 'x.plan', '--model', 'yolo26s', '--precision', 'fp16'])
    assert args.batches == [1, 8, 16, 32, 64]
    assert args.iters == 50
    assert args.warmup >= 10


def test_rows_have_the_schema_and_the_median_and_per_image_time(tmp_path: Path) -> None:
    be = FakeBackend()
    rows = _measure(tmp_path, be)
    assert [r['batch'] for r in rows] == [1, 8]
    r = rows[1]
    assert set(r) == {
        'arm', 'model', 'precision', 'precision_check', 'plan', 'plan_sha256', 'trt_version', 'device', 'bus_id',
        'method', 'input_kind', 'inputs_sha256', 'batch', 'iters', 'warmup', 'median_ms', 'min_ms', 'max_ms',
        'ms_per_image',
    }  # fmt: skip
    assert r['plan_sha256'] == hashlib.sha256(b'plan-bytes').hexdigest()
    assert r['median_ms'] == 17.0  # 16, 17, 18, 16, 17
    assert r['ms_per_image'] == pytest.approx(17.0 / 8)
    assert r['bus_id'] == '00000000:03:00.0'
    assert r['input_kind'] == 'random'
    assert be.session.calls == [(1, 5, 3, False), (8, 5, 3, False)]


def test_count_precisions_reads_the_inspector_formats() -> None:
    info = json.dumps(
        {
            'Layers': [
                {'Outputs': [{'Format/Datatype': 'Row major linear FP16'}]},
                {'Outputs': [{'Format/Datatype': 'Row major linear FP32'}]},
            ]
        }
    )
    assert trt_arm.count_precisions(info) == {'fp16': 1, 'fp32': 1}
    assert trt_arm.count_precisions(json.dumps({'Layers': ['conv1', 'conv2']})) is None
    assert trt_arm.count_precisions('not json') is None


def test_a_fp16_label_on_an_engine_with_no_fp16_layer_is_refused(tmp_path: Path) -> None:
    facts = trt_arm.EngineFacts('b', {'fp32': 30}, False)
    with pytest.raises(SystemExit, match='engine layers'):
        _measure(tmp_path, FakeBackend(facts))


def test_a_fp32_label_on_a_half_engine_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match='engine layers'):
        _measure(tmp_path, precision='fp32')


def test_the_manifest_can_contradict_the_label(tmp_path: Path) -> None:
    sha = hashlib.sha256(b'plan-bytes').hexdigest()
    manifest = tmp_path / 'mm.json'
    manifest.write_text(json.dumps({'plans': {'yolo': {'sha256': sha, 'precision': 'fp32'}}}))
    with pytest.raises(SystemExit, match='models manifest'):
        _measure(tmp_path, manifest=manifest)


def test_the_manifest_confirms_the_label_and_the_row_says_how(tmp_path: Path) -> None:
    sha = hashlib.sha256(b'plan-bytes').hexdigest()
    manifest = tmp_path / 'mm.json'
    manifest.write_text(json.dumps({'plans': {'yolo': {'sha256': sha, 'precision': 'fp16'}}}))
    assert _measure(tmp_path, manifest=manifest)[0]['precision_check'] == 'manifest+inspector'


def test_a_label_nothing_confirms_is_refused_unless_said_so(tmp_path: Path) -> None:
    blind = trt_arm.EngineFacts('b', None, False)
    with pytest.raises(SystemExit, match='nothing confirms'):
        _measure(tmp_path, FakeBackend(blind))
    rows = _measure(tmp_path, FakeBackend(blind), allow_unverified_precision=True)
    assert rows[0]['precision_check'] == 'unverified'


def test_noise_is_refused_for_a_plan_with_nms_inside(tmp_path: Path) -> None:
    nms = trt_arm.EngineFacts('b', {'fp16': 3}, True)
    with pytest.raises(SystemExit, match='NMS'):
        _measure(tmp_path, FakeBackend(nms))
    assert (
        _measure(tmp_path, FakeBackend(nms), allow_random_input=True)[0]['input_kind'] == 'random'
    )
    rows = _measure(
        tmp_path, FakeBackend(nms), inputs={'images': np.zeros((64, 3, 4, 4))}, inputs_sha256='ee'
    )
    assert rows[0]['input_kind'] == 'real'
    assert rows[0]['inputs_sha256'] == 'ee'


def test_load_inputs_returns_the_arrays_and_the_file_hash(tmp_path: Path) -> None:
    f = tmp_path / 'in.npz'
    np.savez(f, images=np.ones((2, 3)))
    arrays, sha = trt_arm.load_inputs(f)
    assert arrays['images'].shape == (2, 3)
    assert sha == hashlib.sha256(f.read_bytes()).hexdigest()


def test_the_result_line_is_the_median_of_the_named_batch(tmp_path: Path) -> None:
    rows = _measure(tmp_path)
    line = json.loads(trt_arm.result_line(rows, 8))
    assert (line['value'], line['unit']) == (17.0, 'ms')
    assert line['raw']['batch'] == 8
    with pytest.raises(SystemExit, match='not one of'):
        trt_arm.result_line(rows, 64)


def test_main_writes_one_json_line_per_batch_and_the_result_line_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(trt_arm, 'real_backend', FakeBackend)
    out = tmp_path / 'rows.jsonl'
    code = trt_arm.main(
        ['--plan', str(_plan(tmp_path)), '--model', 'm', '--precision', 'fp16', '--batches', '1', '32',
         '--iters', '4', '--result-batch', '32', '--out', str(out)]
    )  # fmt: skip
    assert code == 0
    assert [json.loads(x)['batch'] for x in out.read_text().splitlines()] == [1, 32]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])['unit'] == 'ms'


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
