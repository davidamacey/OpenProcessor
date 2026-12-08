"""``export/scrfd_end2end.py``: SCRFD with its decode and NMS in the graph.

The source graph is a stand-in: nine graph inputs (the stride tensors the batch-patched SCRFD ends
in) passed through ``Identity``, so the test feeds the stride tensors directly. The end-to-end
graph is run by onnxruntime on the CPU; the expected boxes are worked by hand below (anchor centre
on the stride grid, distances in strides), not by a second decoder.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

scrfd_end2end = importlib.import_module('scrfd_end2end')
scrfd_constants = importlib.import_module('scrfd_constants')
ultralytics_export = importlib.import_module('ultralytics_export')

#: Anchors per stride at 640 x 640 with two anchors per centre: 80x80x2, 40x40x2, 20x20x2.
ANCHORS = {8: 12800, 16: 3200, 32: 800}
LAST_DIM = {'score': 1, 'bbox': 4, 'kps': 10}


def _source(opset: int = 13, *, unsqueeze: bool = False) -> onnx.ModelProto:
    """A graph whose outputs are the nine stride tensors, fed from nine extra inputs."""
    names = [f'{kind}_{stride}' for kind in LAST_DIM for stride in ANCHORS]
    inputs = [helper.make_tensor_value_info('input.1', TensorProto.FLOAT, ['batch', 3, 640, 640])]
    outputs, nodes = [], []
    for name in names:
        kind, stride = name.split('_')
        shape: list[str | int] = ['batch', ANCHORS[int(stride)], LAST_DIM[kind]]
        inputs.append(helper.make_tensor_value_info(f'raw_{name}', TensorProto.FLOAT, shape))
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        nodes.append(helper.make_node('Identity', [f'raw_{name}'], [name]))
    if unsqueeze:  # a node whose ``axes`` moved from an attribute to an input at opset 13
        nodes.append(helper.make_node('Unsqueeze', ['raw_score_8'], ['unused_u'], axes=[0]))
        outputs.append(helper.make_tensor_value_info('unused_u', TensorProto.FLOAT, None))
    graph = helper.make_graph(nodes, 'scrfd_stub', inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
    model.ir_version = 9
    return model


def _feed(batch: int) -> dict[str, np.ndarray]:
    feed = {'input.1': np.zeros((batch, 3, 640, 640), np.float32)}
    for stride, count in ANCHORS.items():
        for kind, width in LAST_DIM.items():
            feed[f'raw_{kind}_{stride}'] = np.zeros((batch, count, width), np.float32)
    return feed


def _run(model: onnx.ModelProto, feed: dict[str, np.ndarray]) -> np.ndarray:
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    wanted = {i.name for i in session.get_inputs()}
    (out,) = session.run(None, {k: v for k, v in feed.items() if k in wanted})
    return out


def _put(
    feed: dict[str, np.ndarray],
    image: int,
    stride: int,
    anchor: int,
    score: float,
    dist: list[float],
) -> None:
    feed[f'raw_score_{stride}'][image, anchor, 0] = score
    feed[f'raw_bbox_{stride}'][image, anchor] = dist


def _three_faces(feed: dict[str, np.ndarray]) -> None:
    """Image 0: A, B (overlapping A) and C. Image 1: C only. A decoy under the threshold in both.

    Stride 8 has 80 columns: anchor 820 is centre 410, ``(10, 5) * 8 = (80, 40)``; distances
    ``(2, 2, 4, 4)`` strides give ``[64, 24, 112, 72]`` (A). Anchor 822 is centre 411, ``(88, 40)``:
    ``[72, 24, 120, 72]`` (B), IoU with A 1920 / 2688 = 0.714. Stride 16 has 40 columns: anchor 840
    is centre 420, ``(20, 10) * 16 = (320, 160)``; distances ``(1, 1, 1, 1)`` give
    ``[304, 144, 336, 176]`` (C). Stride 32 anchor 0 scores 0.49, under the threshold.
    """
    _put(feed, 0, 8, 820, 0.9, [2, 2, 4, 4])
    _put(feed, 0, 8, 822, 0.8, [2, 2, 4, 4])
    _put(feed, 0, 16, 840, 0.7, [1, 1, 1, 1])
    _put(feed, 0, 32, 0, 0.49, [1, 1, 1, 1])
    _put(feed, 1, 16, 840, 0.7, [1, 1, 1, 1])
    _put(feed, 1, 32, 0, 0.49, [1, 1, 1, 1])


def test_three_anchors_decode_to_the_hand_worked_boxes_and_the_overlapping_pair_is_suppressed() -> (
    None
):
    feed = _feed(2)
    _three_faces(feed)

    out = _run(scrfd_end2end.append_end2end(_source()), feed)

    np.testing.assert_allclose(
        out[0, :2],
        [[64, 24, 112, 72, 0.9, 0], [304, 144, 336, 176, 0.7, 0]],
        rtol=1e-6,
    )
    np.testing.assert_allclose(out[1, :1], [[304, 144, 336, 176, 0.7, 0]], rtol=1e-6)


def test_the_rest_is_padded_with_zero_rows_to_300() -> None:
    feed = _feed(2)
    _three_faces(feed)

    out = _run(scrfd_end2end.append_end2end(_source()), feed)

    assert out.shape == (2, 300, 6)
    assert not out[0, 2:].any()
    assert not out[1, 1:].any()


@pytest.mark.parametrize('batch', [1, 4])
def test_the_output_is_batch_by_300_by_6_and_empty_when_nothing_passes(batch: int) -> None:
    model = scrfd_end2end.append_end2end(_source())

    out = _run(model, _feed(batch))

    assert out.shape == (batch, 300, 6)
    assert not out.any()


def test_a_stale_shape_hint_of_the_patched_model_does_not_break_the_load() -> None:
    """The real batch-patched SCRFD hints its scores as ``[n, 1]`` (rank 2, from before the patch) and
    its Reshape takes the shape from a computed tensor, so only that hint is left once the outputs go."""
    source = _source()
    graph = source.graph
    for stride in ANCHORS:
        name = f'score_{stride}'
        shape_in = f'shape_{name}'
        graph.input.append(helper.make_tensor_value_info(shape_in, TensorProto.INT64, [3]))
        node = next(n for n in graph.node if list(n.output) == [name])
        node.op_type = 'Reshape'
        node.input.append(shape_in)
        graph.value_info.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, ['unk__1', 1])
        )
    model = scrfd_end2end.append_end2end(source)
    feed = _feed(1)
    for stride, count in ANCHORS.items():
        feed[f'shape_score_{stride}'] = np.array([1, count, 1], np.int64)

    out = _run(model, feed)

    assert out.shape == (1, 300, 6)


def test_the_declared_output_is_the_fused_head_the_photo_stack_checks(tmp_path: Path) -> None:
    out = tmp_path / 'scrfd_end2end.onnx'
    onnx.save(scrfd_end2end.append_end2end(_source()), str(out))

    assert ultralytics_export.inspect_fused_output(out) == ('output0', [300, 6])
    only = onnx.load(str(out)).graph.output
    assert [d.dim_param or d.dim_value for d in only[0].type.tensor_type.shape.dim] == [
        'batch',
        300,
        6,
    ]


def test_the_landmark_branch_is_pruned_and_every_added_node_is_prefixed() -> None:
    before = _source()
    after = scrfd_end2end.append_end2end(before)

    kps_inputs = [i for n in after.graph.node for i in n.input if 'kps' in i]
    assert kps_inputs == []
    added = [n for n in after.graph.node if n.op_type != 'Identity']
    assert added
    assert all(n.name.startswith(scrfd_end2end.NODE_PREFIX) for n in added)


def test_a_graph_without_the_stride_outputs_is_refused() -> None:
    model = _source()
    del model.graph.output[0]

    with pytest.raises(ValueError, match='make_batch_dynamic'):
        scrfd_end2end.append_end2end(model)


def test_an_older_opset_is_converted_so_the_appended_nodes_are_valid() -> None:
    feed = _feed(1)
    _put(feed, 0, 16, 840, 0.7, [1, 1, 1, 1])

    model = scrfd_end2end.append_end2end(_source(opset=11, unsqueeze=True))

    assert next(o.version for o in model.opset_import if o.domain == '') >= 13
    out = _run(model, feed)
    np.testing.assert_allclose(out[0, :1], [[304, 144, 336, 176, 0.7, 0]], rtol=1e-6)


def test_the_anchor_tables_have_one_row_per_anchor_of_the_three_strides() -> None:
    centres, signed = scrfd_end2end.anchor_tables()

    assert centres.shape == signed.shape == (sum(ANCHORS.values()), 4)
    assert centres[820].tolist() == [80, 40, 80, 40]
    assert centres[ANCHORS[8] + 840].tolist() == [320, 160, 320, 160]
    assert signed[0].tolist() == [-8, -8, 8, 8]
    assert signed[-1].tolist() == [-32, -32, 32, 32]


def test_the_thresholds_are_the_photo_engines() -> None:
    from src.services.engine_inference import FACE_CONFIDENCE, FACE_NMS

    assert scrfd_end2end.SCORE_MIN == FACE_CONFIDENCE
    assert scrfd_end2end.NMS_IOU == FACE_NMS
    assert scrfd_constants.FPN_STRIDES == [8, 16, 32]
    assert scrfd_constants.INPUT_SIZE == 640
