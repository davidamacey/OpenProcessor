"""The identity text reader's export: the config check, the wrapped graph and the shipped Triton
``config.pbtxt`` (``export/export_identity_text_reader.py``). The model files and TensorRT are not
needed: the graph test builds a small graph of the same input and outputs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'export'))

exp = importlib.import_module('export_identity_text_reader')


def _model_config(**over: Any) -> dict[str, Any]:
    return {**exp.EXPECTED_CONFIG, 'region_names': ['Unknown'], **over}


def test_a_config_equal_to_the_plan_constants_is_accepted() -> None:
    exp.check_config(_model_config())


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('img_width', 96),
        ('alphabet', 'ABC_'),
        ('pad_char', '-'),
        ('max_plate_slots', 8),
        ('image_color_mode', 'grayscale'),
        ('keep_aspect_ratio', True),
        ('interpolation', 'cubic'),
    ],
)
def test_a_config_that_differs_from_the_plan_constants_is_refused(key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=key):
        exp.check_config(_model_config(**{key: value}))


def test_a_missing_key_is_refused() -> None:
    config = _model_config()
    del config['pad_char']
    with pytest.raises(ValueError, match='pad_char'):
        exp.check_config(config)


def _source_graph(path: Path, weights: np.ndarray) -> None:
    """A graph with the reader's interface: uint8 NHWC ``input``, ``plate`` [N, 10, 37] softmax
    probabilities and a ``region`` head that only the region output needs."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    height, width = exp.EXPECTED_CONFIG['img_height'], exp.EXPECTED_CONFIG['img_width']
    classes = len(exp.EXPECTED_CONFIG['alphabet'])
    inits = [
        numpy_helper.from_array(weights, 'w_plate'),
        numpy_helper.from_array(np.ones((3, 66), np.float32), 'w_region'),
        numpy_helper.from_array(np.array([0, exp.SLOTS, classes], np.int64), 'slot_shape'),
    ]
    nodes = [
        helper.make_node('Cast', ['input'], ['f'], to=TensorProto.FLOAT),
        helper.make_node('ReduceMean', ['f'], ['mean'], axes=[1, 2], keepdims=0),
        helper.make_node('MatMul', ['mean', 'w_plate'], ['flat']),
        helper.make_node('Reshape', ['flat', 'slot_shape'], ['logits']),
        helper.make_node('Softmax', ['logits'], ['plate'], axis=2),
        helper.make_node('MatMul', ['mean', 'w_region'], ['region_logits']),
        helper.make_node('Softmax', ['region_logits'], ['region'], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        'reader',
        [helper.make_tensor_value_info('input', TensorProto.UINT8, ['n', height, width, 3])],
        [
            helper.make_tensor_value_info('plate', TensorProto.FLOAT, ['n', exp.SLOTS, classes]),
            helper.make_tensor_value_info('region', TensorProto.FLOAT, ['n', 66]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 15)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_the_wrapped_graph_takes_planes_and_answers_the_argmax(tmp_path: Path) -> None:
    import onnx
    import onnxruntime as ort

    classes = len(exp.EXPECTED_CONFIG['alphabet'])
    rng = np.random.default_rng(7)
    weights = rng.normal(size=(3, exp.SLOTS * classes)).astype(np.float32) * 0.05
    source = tmp_path / 'source.onnx'
    _source_graph(source, weights)

    wrapped = exp.wrap_graph(source, tmp_path / 'wrapped.onnx')

    graph = onnx.load(str(wrapped)).graph
    assert [i.name for i in graph.input] == ['x']
    assert [o.name for o in graph.output] == ['indices', 'scores']
    assert 'w_region' not in {t.name for t in graph.initializer}, 'the region head is pruned'

    height, width = exp.EXPECTED_CONFIG['img_height'], exp.EXPECTED_CONFIG['img_width']
    planes = rng.integers(0, 256, size=(4, 3, height, width), dtype=np.uint8)
    indices, scores = ort.InferenceSession(str(wrapped)).run(None, {'x': planes})

    channels = planes.astype(np.float32).mean(axis=(2, 3))
    logits = (channels @ weights).reshape(4, exp.SLOTS, classes)
    probs = np.exp(logits - logits.max(axis=2, keepdims=True))
    probs /= probs.sum(axis=2, keepdims=True)
    assert indices.dtype == np.int32
    assert indices.shape == (4, exp.SLOTS)
    np.testing.assert_array_equal(indices, probs.argmax(axis=2))
    np.testing.assert_allclose(scores, probs.max(axis=2), rtol=1e-5)


def test_the_wrapped_graph_casts_the_uint8_input_before_anything_else(tmp_path: Path) -> None:
    """TensorRT takes a uint8 network input only into a Cast (its ONNX parser refuses a Transpose of
    it: "first input has type UInt8 but must have type Float, Half, ..."), so the planes are cast to
    float32 first and the transpose and the source graph's own cast and scale follow."""
    import onnx
    from onnx import TensorProto

    classes = len(exp.EXPECTED_CONFIG['alphabet'])
    source = tmp_path / 'source.onnx'
    _source_graph(source, np.zeros((3, exp.SLOTS * classes), np.float32))

    model = onnx.load(str(exp.wrap_graph(source, tmp_path / 'wrapped.onnx')))
    onnx.checker.check_model(model, full_check=True)

    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.UINT8
    first = model.graph.node[0]
    assert first.op_type == 'Cast'
    assert list(first.input) == ['x']
    assert [a.i for a in first.attribute if a.name == 'to'] == [TensorProto.FLOAT]
    assert [n.op_type for n in model.graph.node if 'x' in n.input] == ['Cast']
    second = model.graph.node[1]
    assert second.op_type == 'Transpose'
    assert list(second.input) == list(first.output)


def test_a_graph_with_another_input_is_refused(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node('Identity', ['a'], ['plate'])],
        'other',
        [helper.make_tensor_value_info('a', TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info('plate', TensorProto.FLOAT, [1])],
    )
    path = tmp_path / 'other.onnx'
    onnx.save(helper.make_model(graph), str(path))
    with pytest.raises(ValueError, match='inputs'):
        exp.wrap_graph(path, tmp_path / 'out.onnx')


def test_the_shipped_config_is_what_the_exporter_writes(tmp_path: Path) -> None:
    exp.create_triton_config(tmp_path)
    shipped = (ROOT / 'models' / exp.MODEL_NAME / 'config.pbtxt').read_text()
    assert shipped == (tmp_path / 'config.pbtxt').read_text()


def test_the_download_refuses_a_file_that_is_not_the_pinned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Fake:
        def __enter__(self) -> Fake:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, _size: int) -> list[bytes]:
            return [b'not the model']

    monkeypatch.setattr(exp.requests, 'get', lambda *_a, **_k: Fake())
    with pytest.raises(ValueError, match='pinned'):
        exp.download(tmp_path)
    assert list(tmp_path.iterdir()) == [], 'a refused file is not kept'
