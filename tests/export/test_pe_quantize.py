"""``export/pe_quantize.py``: the INT8 recipe of the L14 crop encoder (plan 14 TK6a, E3).

ModelOpt is in the export image only, so the quantiser is a stand-in that writes a Q/DQ graph the way the real one
would (a ``QuantizeLinear`` / ``DequantizeLinear`` pair on the weights of the nodes it was allowed to touch). What is
checked is what this repository decides: the calibration data (letterboxed crops of public photos, grey padding,
the model's own normalisation), the nodes kept FP32, the refusal of a graph that is not quantised or that touched an
excluded node, the gate on photos the calibration did not see, and that nothing serves the model yet.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

pq = importlib.import_module('pe_quantize')
model_sources = importlib.import_module('model_sources')

INPUT = 'images'


def _graph(
    path: Path, *, names: tuple[str, ...] = ('/model/conv1/Conv', '/model/blocks/MatMul')
) -> Path:
    """``images [B, 3, 8, 8]`` through two weighted nodes to ``embedding_rows [B, 1, 4]``."""
    rng = np.random.default_rng(0)
    nodes, inits, previous = [], [], INPUT
    width = 192
    for i, name in enumerate(names):
        weight = numpy_helper.from_array(
            rng.standard_normal((width, width)).astype(np.float32), f'w{i}'
        )
        inits.append(weight)
        flat = f'flat{i}'
        if i == 0:
            nodes.append(helper.make_node('Reshape', [previous, 'shape'], [flat]))
            inits.append(numpy_helper.from_array(np.array([-1, width], np.int64), 'shape'))
            previous = flat
        out = f'y{i}'
        nodes.append(helper.make_node('MatMul', [previous, f'w{i}'], [out], name=name))
        previous = out
    nodes.append(helper.make_node('Slice', [previous, 'starts', 'ends', 'axes'], ['head']))
    inits += [
        numpy_helper.from_array(np.array([0], np.int64), 'starts'),
        numpy_helper.from_array(np.array([4], np.int64), 'ends'),
        numpy_helper.from_array(np.array([1], np.int64), 'axes'),
    ]
    nodes.append(helper.make_node('Reshape', ['head', 'rows'], ['embedding_rows']))
    inits.append(numpy_helper.from_array(np.array([-1, 1, 4], np.int64), 'rows'))
    graph = helper.make_graph(
        nodes,
        'tiny',
        [helper.make_tensor_value_info(INPUT, TensorProto.FLOAT, ['batch', 3, 8, 8])],
        [helper.make_tensor_value_info('embedding_rows', TensorProto.FLOAT, ['batch', 1, 4])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


class FakeQuantize:
    """What ``modelopt.onnx.quantization.quantize`` does to a graph, reduced to its Q/DQ pairs."""

    def __init__(self, *, touch_everything: bool = False, quantise: bool = True) -> None:
        self.calls: list[dict[str, Any]] = []
        self.touch_everything = touch_everything
        self.quantise = quantise

    def __call__(self, onnx_path: str, **kwargs: Any) -> None:
        self.calls.append({'onnx_path': onnx_path, **kwargs})
        model = onnx.load(onnx_path)
        skip = re.compile('|'.join(kwargs['nodes_to_exclude']))
        if self.quantise:
            for node in list(model.graph.node):
                if node.op_type != 'MatMul' or (
                    skip.match(node.name) and not self.touch_everything
                ):
                    continue
                weight = node.input[1]
                q, dq = f'{weight}_q', f'{weight}_dq'
                model.graph.node.extend(
                    [
                        helper.make_node('QuantizeLinear', [weight, f'{weight}_s'], [q]),
                        helper.make_node('DequantizeLinear', [q, f'{weight}_s'], [dq]),
                    ]
                )
                model.graph.initializer.append(
                    numpy_helper.from_array(np.array(0.1, np.float32), f'{weight}_s')
                )
                node.input[1] = dq
        onnx.save(model, kwargs['output_path'])


def _photos(count: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (60 + 4 * i, 90, 3), dtype=np.uint8) for i in range(count)]


def test_a_crop_is_the_boxes_letterbox_through_the_models_normalisation() -> None:
    wide = np.full((20, 80, 3), 255, np.uint8)  # a white 4:1 region
    crop = pq.letterboxed(wide, 16)
    assert crop.shape == (3, 16, 16)
    assert crop.dtype == np.float32
    grey = (pq.FILL / 255 - 0.5) / 0.5
    assert crop[:, 0, 0] == pytest.approx(grey, abs=1e-5)  # padding above the fitted strip
    assert crop[:, 8, 8] == pytest.approx(1.0)  # white through (x / 255 - 0.5) / 0.5
    assert crop.min() >= -1.0
    assert crop.max() <= 1.0


def test_every_photo_gives_six_regions_and_the_array_is_one_batch_of_crops() -> None:
    photos = _photos(3)
    assert len(pq.crops_of(photos[0])) == 6
    array = pq.crop_array(photos, 16)
    assert array.shape == (18, 3, 16, 16)


def test_the_quantiser_gets_the_calibration_the_exclusions_and_fp32_for_the_rest(
    tmp_path: Path,
) -> None:
    fake = FakeQuantize()
    calibration = pq.crop_array(_photos(2), 8)
    out = pq.quantize_int8(
        _graph(tmp_path / 'cut.onnx'), tmp_path / 'o' / 'q.onnx', calibration, quantize=fake
    )
    (call,) = fake.calls
    assert call['quantize_mode'] == 'int8'
    assert call['high_precision_dtype'] == 'fp32'
    assert call['disable_mha_qdq'] is True
    assert call['nodes_to_exclude'] == list(pq.EXCLUDE)
    assert set(call['calibration_data']) == {INPUT}
    assert call['calibration_data'][INPUT] is calibration
    assert out.is_file()
    nodes = {n.name: n for n in onnx.load(str(out)).graph.node}
    assert nodes['/model/blocks/MatMul'].input[1].endswith('_dq')  # quantised
    assert nodes['/model/conv1/Conv'].input[1] == 'w0'  # kept FP32


def test_a_graph_with_nothing_quantised_is_refused(tmp_path: Path) -> None:
    with pytest.raises(pq.GateError, match='nothing was quantised'):
        pq.quantize_int8(
            _graph(tmp_path / 'cut.onnx'),
            tmp_path / 'q.onnx',
            pq.crop_array(_photos(1), 8),
            quantize=FakeQuantize(quantise=False),
        )


def test_a_quantiser_that_touched_an_excluded_node_is_refused(tmp_path: Path) -> None:
    with pytest.raises(pq.GateError, match='/model/conv1/MatMul'):
        pq.quantize_int8(
            _graph(tmp_path / 'cut.onnx', names=('/model/conv1/MatMul', '/model/blocks/MatMul')),
            tmp_path / 'q.onnx',
            pq.crop_array(_photos(1), 8),
            quantize=FakeQuantize(touch_everything=True),
        )


def test_the_gate_passes_only_when_every_crop_reaches_the_bar() -> None:
    passed = pq.gate(np.array([0.9995, 0.9999]))
    failed = pq.gate(np.array([0.9995, 0.998]))
    assert (passed.passed, failed.passed) == (True, False)
    assert failed.min_cosine == pytest.approx(0.998)
    assert failed.bar == pq.COSINE_BAR
    with pytest.raises(pq.GateError):
        pq.gate(np.array([]))


def test_the_cosine_of_a_graph_with_itself_is_one(tmp_path: Path) -> None:
    graph = _graph(tmp_path / 'cut.onnx')
    values = pq.cosines(
        graph, graph, np.random.default_rng(1).standard_normal((5, 3, 8, 8)).astype(np.float32)
    )
    assert values == pytest.approx(np.ones(5))


def test_a_run_calibrates_on_all_but_the_gate_photos_and_writes_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pq, 'SIZE', 8)
    monkeypatch.setattr(pq, 'crop_array', lambda photos, size=8: _stub_array(photos))
    fake = FakeQuantize()
    photos = _photos(pq.GATE_PHOTOS + 3)
    report = pq.run(_graph(tmp_path / 'cut.onnx'), tmp_path / 'out', photos, quantize=fake)
    assert (report.calibration_photos, report.calibration_crops) == (3, 18)
    assert report.gate_crops == pq.GATE_PHOTOS * 6
    assert (tmp_path / 'out' / 'report.json').is_file()
    assert (tmp_path / 'out' / 'pe_crop_encoder_int8.onnx').is_file()
    with pytest.raises(pq.GateError, match='more than'):
        pq.run(
            _graph(tmp_path / 'cut2.onnx'), tmp_path / 'o2', photos[: pq.GATE_PHOTOS], quantize=fake
        )


def _stub_array(photos: list[np.ndarray]) -> np.ndarray:
    return (
        np.random.default_rng(len(photos))
        .standard_normal((6 * len(photos), 3, 8, 8))
        .astype(np.float32)
    )


def test_nothing_serves_the_int8_model_until_the_engine_key_has_the_precision() -> None:
    """No recipe (an install of the name is refused as having no recipe) and no committed config: a model named
    int8 that ran as an FP16 engine would be a lie, so the name is not a repository model yet."""
    assert model_sources.recipe_of(pq.MODEL) is None
    assert not (ROOT / 'models' / pq.MODEL).exists()
    assert model_sources.recipe_of(pq.SOURCE_MODEL) is not None
