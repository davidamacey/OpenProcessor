"""SCRFD with its decode and NMS in the graph: one output ``[batch, 300, 6]`` for the video engine.

The batch-patched SCRFD ONNX (``scrfd_onnx.make_batch_dynamic``) ends in nine stride tensors
(``score_*``, ``bbox_*``, ``kps_*``). The photo engine decodes them in Rust
(``engine/crates/frame_engine/src/branches/faces/scrfd.rs``); here the same arithmetic is appended to the
graph so ``nvinfer`` produces the tensor YOLO26's one-to-one head already is, and one parser serves
both:

* per stride, the anchor centres sit on the stride grid (``(index % cols) * stride``, two anchors
  per centre) and the four distances are in strides: ``x1 = cx - l * s``, ``x2 = cx + r * s``;
* the score threshold and the NMS IoU are the photo engine's (``FACE_CONFIDENCE``, ``FACE_NMS``);
* ONNX ``NonMaxSuppression`` (opset 11) keeps a box unless its IoU with a better one is *greater*
  than the threshold, as the photo engine's ``<= threshold`` does; it has no ``+1`` area
  convention, which the comparison against the photo engine's faces bounds (IoU 0.95);
* rows are ``x1, y1, x2, y2, score, class`` with class 0 (``face``) in letterboxed input pixels,
  best score first, padded with zero rows to 300 per image (``ScatterND``).

The landmarks are not exported: the engine needs boxes only, and alignment happens on the still in
the photo engine. Letterbox: the photo engine puts a frame at the top-left of the input
(``passes.rs`` ``whole_pass``), which is ``symmetric-padding=0`` for ``nvinfer``.

References: ONNX operators ``NonMaxSuppression``, ``GatherND``, ``ScatterND`` (https://onnx.ai/onnx/operators/);
the TensorRT 10.16 ONNX operator table lists ``NonMaxSuppression`` as supported for FP32 and FP16
(https://github.com/onnx/onnx-tensorrt/blob/10.16-GA/docs/operators.md).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, version_converter
from scrfd_constants import BBOX_NAMES, FPN_STRIDES, INPUT_SIZE, NUM_ANCHORS, SCORE_NAMES


if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

#: The photo engine's face threshold and NMS IoU (``src/services/engine_inference.py``
#: ``FACE_CONFIDENCE`` and ``FACE_NMS``; a test keeps them equal: the export image does not carry
#: that module's dependencies).
SCORE_MIN = 0.5
NMS_IOU = 0.4
MAX_DET = 300
FACE_CLASS_NAMES = ['face']
OUTPUT_NAME = 'output0'
#: The opset the appended nodes need: ``ScatterND`` and ``GatherND`` 13, ``ReduceSum`` with its axes
#: as an input 13, ``NonMaxSuppression`` 11.
MIN_OPSET = 13
#: Names of the nodes this module adds all start with this, so the INT8 step can keep them FP32.
NODE_PREFIX = 'op_e2e/'


def anchor_tables() -> tuple[np.ndarray, np.ndarray]:
    """Per anchor over the three strides: ``[x, y, x, y]`` of its centre and the signed stride.

    The signed stride (``-s, -s, +s, +s``) times the four distances, added to the centre, is the
    box ``x1, y1, x2, y2``.
    """
    centres, signed = [], []
    for stride in FPN_STRIDES:
        cols = INPUT_SIZE // stride
        count = cols * cols * NUM_ANCHORS
        centre = np.arange(count) // NUM_ANCHORS
        cx = ((centre % cols) * stride).astype(np.float32)
        cy = ((centre // cols) * stride).astype(np.float32)
        centres.append(np.stack([cx, cy, cx, cy], axis=1))
        signed.append(np.tile(np.array([-1, -1, 1, 1], np.float32) * stride, (count, 1)))
    return np.concatenate(centres), np.concatenate(signed)


class _Builder:
    """Collects the nodes and initializers this module appends; every name carries the prefix."""

    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []

    def const(self, name: str, value: np.ndarray) -> str:
        full = f'{NODE_PREFIX}const/{name}'
        self.initializers.append(numpy_helper.from_array(value, full))
        return full

    def op(
        self, op_type: str, inputs: list[str], name: str, *, out: str | None = None, **attrs: Any
    ) -> str:
        full = f'{NODE_PREFIX}{name}'
        result = out or full
        self.nodes.append(helper.make_node(op_type, inputs, [result], name=full, **attrs))
        return result


def _append_decode_and_nms(b: _Builder, scores_in: list[str], bbox_in: list[str]) -> None:
    """Append the decode and NMS nodes; the last one writes ``OUTPUT_NAME``."""
    centres, signed = anchor_tables()
    scores = b.op('Concat', scores_in, 'scores', axis=1)  # [B, N, 1]
    dist = b.op('Concat', bbox_in, 'dist', axis=1)  # [B, N, 4]
    boxes = b.op(
        'Add',
        [b.const('centres', centres), b.op('Mul', [dist, b.const('signed', signed)], 'offset')],
        'boxes',
    )
    scores_t = b.op('Transpose', [scores], 'scores_t', perm=[0, 2, 1])  # [B, 1, N]
    selected = b.op(
        'NonMaxSuppression',
        [
            boxes,
            scores_t,
            b.const('max_out', np.array(MAX_DET, np.int64)),
            b.const('iou', np.array(NMS_IOU, np.float32)),
            b.const('score_min', np.array(SCORE_MIN, np.float32)),
        ],
        'nms',
    )  # [S, 3]: batch, class, box
    pick = b.op('Gather', [selected, b.const('pick', np.array([0, 2], np.int64))], 'pick', axis=1)
    rows_box = b.op('GatherND', [boxes, pick], 'rows_box')  # [S, 4]
    rows_score = b.op('GatherND', [scores, pick], 'rows_score')  # [S, 1]
    zeros = b.op(
        'ConstantOfShape',
        [b.op('Shape', [rows_score], 'rows_shape')],
        'class_col',
        value=numpy_helper.from_array(np.zeros(1, np.float32)),
    )
    rows = b.op('Concat', [rows_box, rows_score, zeros], 'rows', axis=1)  # [S, 6]
    _pad_rows(b, scores, pick, rows)


def _pad_rows(b: _Builder, scores: str, pick: str, rows: str) -> None:
    """Scatter the selected rows into ``[batch, 300, 6]`` zeros, ``pos`` rows in per image."""
    column, row = (
        b.const('col', np.array([-1, 1], np.int64)),
        b.const('row', np.array([1, -1], np.int64)),
    )
    batch = b.op('Gather', [pick, b.const('zero_idx', np.array([0], np.int64))], 'batch', axis=1)
    batch_flat = b.op('Reshape', [batch, b.const('flat', np.array([-1], np.int64))], 'batch_flat')
    count = b.op(
        'Squeeze',
        [b.op('Shape', [batch_flat], 'count_shape'), b.const('sq', np.array([0], np.int64))],
        'count',
    )
    order = b.op(
        'Range',
        [b.const('start', np.array(0, np.int64)), count, b.const('step', np.array(1, np.int64))],
        'order',
    )
    same = b.op(
        'Equal',
        [b.op('Reshape', [batch_flat, column], 'bi'), b.op('Reshape', [batch_flat, row], 'bj')],
        'same_image',
    )
    earlier = b.op(
        'Less',
        [b.op('Reshape', [order, row], 'oj'), b.op('Reshape', [order, column], 'oi')],
        'earlier',
    )
    both = b.op('Cast', [b.op('And', [same, earlier], 'both')], 'both_f', to=TensorProto.FLOAT)
    pos = b.op(
        'Cast',
        [b.op('ReduceSum', [both, b.const('axis1', np.array([1], np.int64))], 'pos_f', keepdims=0)],
        'pos',
        to=TensorProto.INT64,
    )
    slots = b.op('Concat', [batch, b.op('Reshape', [pos, column], 'pos_col')], 'slots', axis=1)
    batch_size = b.op(
        'Gather',
        [b.op('Shape', [scores], 'scores_shape'), b.const('zero', np.array([0], np.int64))],
        'batch_size',
    )
    shape = b.op(
        'Concat',
        [batch_size, b.const('tail', np.array([MAX_DET, 6], np.int64))],
        'out_shape',
        axis=0,
    )
    empty = b.op(
        'ConstantOfShape',
        [shape],
        'empty',
        value=numpy_helper.from_array(np.zeros(1, np.float32)),
    )
    b.op('ScatterND', [empty, slots, rows], 'padded', out=OUTPUT_NAME)


def _prune(model: onnx.ModelProto) -> None:
    """Drop every node and initializer the graph outputs no longer reach (the landmark branch)."""
    graph = model.graph
    needed = {o.name for o in graph.output}
    keep: list[onnx.NodeProto] = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    kept = [i for i in graph.initializer if i.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(kept)


def _to_opset(model: onnx.ModelProto) -> onnx.ModelProto:
    """The model at opset ``MIN_OPSET`` or above, converted by ONNX's own version converter."""
    current = next(o.version for o in model.opset_import if o.domain in ('', 'ai.onnx'))
    if current >= MIN_OPSET:
        return model
    logger.info(f'  Converting opset {current} -> {MIN_OPSET}')
    return version_converter.convert_version(model, MIN_OPSET)


def append_end2end(model: onnx.ModelProto) -> onnx.ModelProto:
    """``model`` (batch-patched SCRFD) with decode and NMS appended; the output is ``output0``.

    Raises:
        ValueError: A stride tensor the decode needs is not an output of ``model``.
    """
    names = {o.name for o in model.graph.output}
    missing = [n for n in SCORE_NAMES + BBOX_NAMES if n not in names]
    if missing:
        raise ValueError(f'the SCRFD graph has no outputs {missing}: run make_batch_dynamic first')
    model = _to_opset(model)
    graph = model.graph
    batch = graph.input[0].type.tensor_type.shape.dim[0].dim_param or 'batch'
    builder = _Builder()
    _append_decode_and_nms(builder, SCORE_NAMES, BBOX_NAMES)
    del graph.output[:]
    graph.output.append(
        helper.make_tensor_value_info(OUTPUT_NAME, TensorProto.FLOAT, [batch, MAX_DET, 6])
    )
    graph.node.extend(builder.nodes)
    graph.initializer.extend(builder.initializers)
    # The patched model's shape hints predate its Reshape change (scores hinted [n, 1]); once the outputs
    # that declared the right shapes are gone, onnxruntime would read the hints and refuse the Transpose.
    del graph.value_info[:]
    _prune(model)
    onnx.checker.check_model(model)
    return model


def build_end2end(onnx_in: Path, onnx_out: Path) -> Path:
    """Write the end-to-end graph of the batch-patched SCRFD ``onnx_in`` to ``onnx_out``."""
    model = append_end2end(onnx.load(str(onnx_in)))
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(onnx_out))
    logger.info(f'End-to-end SCRFD saved: {onnx_out}')
    return onnx_out
