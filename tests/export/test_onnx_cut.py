"""export/trt: the ONNX cut, the ``uint8`` prefix and the identity proof (plan 09 sections 3.2 and 4.1).

The generic parts run on a tiny graph made with ``onnx.helper``; the YOLO part exports the tiny synthetic
detectors of ``yolo_tiny`` with Ultralytics, cuts them at the head's convolutions and holds the cut to the
NumPy forward of the converter. Nothing here needs TensorRT, a GPU or a real checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import onnx_cut, uint8_input
from trt.sources import yolo as yolo_source
from weights import common, yolo
from yolo_tiny import SIZE, save as _save, synthetic as _synthetic


def _run(path: Path, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    return session.run(None, feed)


def _trunk_and_tail(tmp_path: Path) -> Path:
    """``x -> trunk/scale -> trunk/shift -> tail/topk``: a trunk of two operators and a tail that selects rows."""
    graph = helper.make_graph(
        [
            helper.make_node('Mul', ['x', 'two'], ['scaled'], name='trunk/scale'),
            helper.make_node('Add', ['scaled', 'one'], ['maps'], name='trunk/shift'),
            helper.make_node('Flatten', ['maps'], ['flat'], name='tail/flatten', axis=1),
            helper.make_node('TopK', ['flat', 'k'], ['values', 'index'], name='tail/topk', axis=1),
        ],
        'tiny',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [-1, 3, 4, 4])],
        [
            helper.make_tensor_value_info('values', TensorProto.FLOAT, [-1, 2]),
            helper.make_tensor_value_info('index', TensorProto.INT64, [-1, 2]),
        ],
        [
            numpy_helper.from_array(np.array(2.0, np.float32), 'two'),
            numpy_helper.from_array(np.array(1.0, np.float32), 'one'),
            numpy_helper.from_array(np.array([2], np.int64), 'k'),
        ],
    )
    path = tmp_path / 'tiny.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)]), path)
    return path


def test_the_tensor_leaving_a_module_is_the_one_a_later_node_reads(tmp_path: Path) -> None:
    model = onnx.load(str(_trunk_and_tail(tmp_path)))
    assert onnx_cut.tensors_leaving(model, 'trunk/') == ['maps']
    assert onnx_cut.the_tensor_leaving(model, 'trunk/') == 'maps'
    with pytest.raises(onnx_cut.CutError, match='expected one'):
        onnx_cut.the_tensor_leaving(model, 'tail/')  # values and index both leave
    with pytest.raises(onnx_cut.CutError, match='expected one'):
        onnx_cut.the_tensor_leaving(model, 'nothing/')


def test_the_cut_graph_is_the_trunk_and_computes_what_the_full_graph_did_before_the_tail(
    tmp_path: Path,
) -> None:
    full = _trunk_and_tail(tmp_path)
    cut = onnx_cut.extract_cut(full, tmp_path / 'cut.onnx', 'x', ['maps'])
    assert {n.op_type for n in cut.graph.node} == {'Mul', 'Add'}
    x = np.random.default_rng(1).random((2, 3, 4, 4), dtype=np.float32)
    (maps,) = _run(tmp_path / 'cut.onnx', {'x': x})
    np.testing.assert_array_equal(maps, x * np.float32(2) + np.float32(1))
    assert onnx_cut.output_description(cut, 'maps') == ('float32', (-1, 3, 4, 4))


def test_a_cut_that_keeps_the_tail_or_names_a_tensor_twice_or_misses_is_refused(
    tmp_path: Path,
) -> None:
    full = _trunk_and_tail(tmp_path)
    with pytest.raises(onnx_cut.CutError, match='TopK'):
        onnx_cut.extract_cut(full, tmp_path / 'late.onnx', 'x', ['values'])
    with pytest.raises(onnx_cut.CutError, match='twice'):
        onnx_cut.extract_cut(full, tmp_path / 'twice.onnx', 'x', ['maps', 'maps'])
    with pytest.raises(onnx_cut.CutError, match='cannot cut'):
        onnx_cut.extract_cut(full, tmp_path / 'none.onnx', 'x', ['no_such_tensor'])


# ------------------------------------------------------------------------------------ uint8 prefix


def test_the_uint8_prefix_equals_the_float_graph_on_pixels_over_255(tmp_path: Path) -> None:
    full = _trunk_and_tail(tmp_path)
    cut_path = tmp_path / 'cut.onnx'
    onnx_cut.extract_cut(full, cut_path, 'x', ['maps'])
    prefixed = uint8_input.add_prefix(cut_path, tmp_path / 'cut.u8.onnx')
    pixels = np.random.default_rng(2).integers(0, 256, (2, 3, 4, 4), dtype=np.uint8)
    (got,) = _run(prefixed, {uint8_input.INPUT_NAME: pixels})
    (want,) = _run(cut_path, {'x': pixels.astype(np.float32) / np.float32(255.0)})
    np.testing.assert_array_equal(got, want)


def test_a_graph_that_is_not_float_in_or_not_named_images_out_is_refused(tmp_path: Path) -> None:
    cut_path = tmp_path / 'cut.onnx'
    onnx_cut.extract_cut(_trunk_and_tail(tmp_path), cut_path, 'x', ['maps'])
    once = uint8_input.add_prefix(cut_path, tmp_path / 'once.onnx')
    with pytest.raises(ValueError, match='one float32 image input'):
        uint8_input.add_prefix(once, tmp_path / 'twice.onnx')
    with pytest.raises(ValueError, match='one uint8 input named images'):
        uint8_input.check_input(cut_path)


# ------------------------------------------------------------------------------------------- YOLO


def _images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


@pytest.fixture(scope='module', params=['yolo26n', 'yolo11n'])
def converted(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp(request.param)
    pt = _save(_synthetic(f'{request.param}.yaml'), root / f'{request.param}.pt')
    src = yolo.load_pt(pt, 'https://example.test/synthetic.pt')
    folder = root / 'model'
    yolo.convert(src, folder, 'tiny', 1)
    yolo.verify(folder, src, 'tiny', 1, _images())
    return pt, folder, request.param


def test_a_detector_is_cut_at_the_head_convolutions_and_proved_to_carry_the_weights(
    converted, tmp_path: Path
) -> None:
    pt, folder, name = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path)
    spec = common.load_manifest(folder).spec
    attrs = spec['layers'][-1]['attrs']
    assert len(prepared.cut) == 2 * attrs['nl'] == 6
    assert [c.buffer for c in prepared.cut] == [
        f'{k}.{i}' for k in ('box', 'cls') for i in range(3)
    ]
    assert [c.shape[1] for c in prepared.cut] == [4 * attrs['reg_max']] * 3 + [attrs['nc']] * 3
    assert prepared.size == SIZE
    cut = onnx.load(str(prepared.onnx_path))
    assert [o.name for o in cut.graph.output] == [c.tensor for c in prepared.cut]
    assert not {n.op_type for n in cut.graph.node} & onnx_cut.TAIL_OPERATORS
    assert all(onnx_cut.output_description(cut, c.tensor)[0] == 'float32' for c in prepared.cut)
    # the one-to-one head of YOLO26 is the branch the graph runs
    assert (name == 'yolo26n') == any('one2one_cv2' in c.tensor for c in prepared.cut)
    assert prepared.onnx_sha256 == common.sha256_file(prepared.onnx_path)


def test_a_cut_graph_with_one_changed_weight_is_refused_by_the_identity_proof(
    converted, tmp_path: Path
) -> None:
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path / 'good')
    model = onnx.load(str(prepared.onnx_path))
    target = next(i for i in model.graph.initializer if i.name.endswith('model.0.conv.weight'))
    changed = numpy_helper.to_array(target) * np.float32(1.5)
    target.CopyFrom(numpy_helper.from_array(changed, target.name))
    bad = tmp_path / 'bad.onnx'
    onnx.save(model, bad)
    spec = common.load_manifest(folder).spec
    with pytest.raises(yolo_source.IdentityError, match='not the weights'):
        yolo_source.prove_identity(bad, list(prepared.cut), folder, spec, prepared.size)


def test_a_head_that_is_not_a_detection_head_has_no_cut(converted, tmp_path: Path) -> None:
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path)
    model = onnx.load(str(prepared.onnx_path))
    spec = {'layers': [{'index': 22, 'type': 'Segment', 'attrs': {}}]}
    with pytest.raises(onnx_cut.CutError, match='no product route'):
        yolo_source.cut_map(spec, model)


def test_a_tampered_safetensors_is_refused_by_the_identity_proof(converted, tmp_path: Path) -> None:
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path / 'good')
    other = tmp_path / 'other'
    other.mkdir()
    from safetensors.numpy import load_file, save_file

    tensors = load_file(str(folder / common.MODEL_FILE))
    name = 'model.0.conv.weight'
    tensors[name] = tensors[name] * np.float32(1.5)
    save_file(tensors, str(other / common.MODEL_FILE))
    spec = common.load_manifest(folder).spec
    with pytest.raises(yolo_source.IdentityError):
        yolo_source.prove_identity(
            prepared.onnx_path, list(prepared.cut), other, spec, prepared.size
        )
