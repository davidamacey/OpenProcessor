"""INT8 Q/DQ graphs for the video engine's detectors by ModelOpt post-training quantisation.

``nvinfer`` builds the result as an explicitly quantised engine: the quantisation scales live in
the graph's ``QuantizeLinear`` / ``DequantizeLinear`` nodes, so no calibration cache is needed. Only
the backbone and neck are quantised. The head (YOLO26's ``Detect`` module with its top-k selection;
SCRFD's appended decode and NMS) is excluded node by node (``nodes_to_exclude``) and kept in FP32:
``high_precision_dtype='fp32'`` stops ModelOpt converting the unquantised nodes to FP16 as it does
by default.

Calibration: 512 public COCO photos (``op-bench-v1`` ``coco2k``), decoded and letterboxed here with
Pillow, the way the photo engine prepares that model's input. This is an export script, outside
the pixel guard's scope (``tests/library/test_no_python_pixels.py`` covers ``src/services/library``
and ``src/domain``); it runs in the export image only, never in the API or a worker. For SCRFD the
photos that show a person come first (found by the model's own FP32 YOLO26 sibling), so the
calibration sees faces.

ModelOpt 0.48.0, ``modelopt.onnx.quantization.quantize``:
https://nvidia.github.io/Model-Optimizer/reference/generated/modelopt.onnx.quantization.quantize.html
and the ONNX PTQ guide https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html
(a dict of calibration arrays keyed by input name; a dynamic batch axis calibrates one sample per
step).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from PIL import Image
from scrfd_end2end import NODE_PREFIX

from src.domain.image_geometry import letterbox_geometry


if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

CALIBRATION_COUNT = 512
#: ``score`` of a YOLO26 row at or above which the photo counts as showing the class.
PRESENCE_SCORE = 0.5
_HEAD_PREFIX = re.compile(r'^/model\.(\d+)/')


#: ``modelopt.onnx.quantization.quantize``, called with the keywords ``quantize_int8`` passes.
Quantize = Callable[..., object]


def fit_top_left(width: int, height: int, side: int) -> tuple[int, int]:
    """The photo engine's whole-frame fit for SCRFD: the longer side to ``side``, the other
    truncated (``engine/crates/frame_engine/src/branches/faces/passes.rs`` ``fit``)."""
    if width <= 0 or height <= 0:
        raise ValueError(f'degenerate image size: ({width}, {height})')
    ratio = height / width
    if ratio > 1.0:
        return max(1, int(side / ratio)), side
    return side, max(1, int(side * ratio))


def preprocess(photo: Path, spec: dict[str, Any], fill: int) -> np.ndarray:
    """One photo as the model's network input: ``float32 [3, H, W]`` after the ``nvinfer`` keys.

    ``spec`` is the manifest's ``input``: the letterbox side (``infer-dims``), centred when
    ``symmetric-padding`` is 1 and at the top-left when 0, then ``net-scale-factor * (x - offsets)``
    on RGB pixels. Pillow ``BILINEAR`` is the resample the photo engine's host copy uses.
    """
    _, side_h, side_w = spec['infer-dims']
    if side_h != side_w:
        raise ValueError(f'infer-dims {spec["infer-dims"]} is not square')
    with Image.open(photo) as opened:
        rgb = opened.convert('RGB')
    if spec['model-color-format'] != 0:
        raise ValueError('only RGB models are calibrated here')
    if spec['symmetric-padding']:
        box = letterbox_geometry(rgb.width, rgb.height, side_w)
        new_w, new_h, left, top = box.new_w, box.new_h, box.left, box.top
    else:
        (new_w, new_h), left, top = fit_top_left(rgb.width, rgb.height, side_w), 0, 0
    canvas = np.full((side_h, side_w, 3), fill, np.uint8)
    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas[top : top + new_h, left : left + new_w] = np.asarray(resized)
    offsets = np.asarray(spec['offsets'], np.float32).reshape(3, 1, 1)
    chw = canvas.transpose(2, 0, 1).astype(np.float32)
    return ((chw - offsets) * np.float32(spec['net-scale-factor'])).astype(np.float32)


def photos_with_class(
    run: Callable[[np.ndarray], np.ndarray],
    photos: Sequence[Path],
    spec: dict[str, Any],
    fill: int,
    class_id: int,
    limit: int,
) -> list[Path]:
    """The first ``limit`` photos in which a YOLO26 row of ``class_id`` scores ``PRESENCE_SCORE``.

    ``run`` takes ``[1, 3, H, W]`` and returns ``[1, 300, 6]`` (an onnxruntime session's ``run``);
    the photos are scanned in order and the scan stops at ``limit``.
    """
    found: list[Path] = []
    for photo in photos:
        if len(found) >= limit:
            break
        rows = run(preprocess(photo, spec, fill)[None])[0]
        if np.any((rows[:, 5] == class_id) & (rows[:, 4] >= PRESENCE_SCORE)):
            found.append(photo)
    return found


def calibration_photos(
    photos: Sequence[Path], people: Sequence[Path], count: int = CALIBRATION_COUNT
) -> list[Path]:
    """``count`` photos: ``people`` first (in their order), then the rest of ``photos`` in order."""
    chosen = list(dict.fromkeys(people))[:count]
    seen = set(chosen)
    chosen += [p for p in photos if p not in seen][: count - len(chosen)]
    if len(chosen) < count:
        raise ValueError(f'{len(chosen)} calibration photos, {count} are needed')
    return chosen


def calibration_array(photos: Sequence[Path], spec: dict[str, Any], fill: int) -> np.ndarray:
    """The preprocessed photos as one ``float32 [N, 3, H, W]`` array (about 5 MB a photo)."""
    return np.stack([preprocess(photo, spec, fill) for photo in photos])


def head_node_names(name: str, model: onnx.ModelProto) -> list[str]:
    """The nodes kept in FP32: the decode and NMS of the video engine's graph, whole.

    YOLO26: every node of the last ``/model.<n>/`` module (the ``Detect`` head, whose top-k
    selection produces ``[batch, 300, 6]``). SCRFD: every node ``scrfd_end2end`` appended.

    Raises:
        RuntimeError: No head node is found, so nothing would be protected.
    """
    if name == 'scrfd_10g':
        heads = [n.name for n in model.graph.node if n.name.startswith(NODE_PREFIX)]
    else:
        indexes = [int(m.group(1)) for n in model.graph.node if (m := _HEAD_PREFIX.match(n.name))]
        last = max(indexes, default=-1)
        heads = [n.name for n in model.graph.node if n.name.startswith(f'/model.{last}/')]
    if not heads:
        raise RuntimeError(f'{name}: no head node found, the head would be quantised')
    return heads


def check_quantised(quantised: onnx.ModelProto, heads: Sequence[str]) -> None:
    """Refuse a Q/DQ graph that is not quantised, or whose head was touched.

    Every head node must still exist with no weight or input produced by a ``DequantizeLinear``
    (an INT8 weight would be one), and the backbone must hold ``QuantizeLinear`` nodes.

    Raises:
        RuntimeError: The graph has no ``QuantizeLinear``, or a head node is missing or quantised.
    """
    nodes = {n.name: n for n in quantised.graph.node}
    if not any(n.op_type == 'QuantizeLinear' for n in nodes.values()):
        raise RuntimeError('the graph holds no QuantizeLinear node: nothing was quantised')
    dequantised = {o for n in nodes.values() if n.op_type == 'DequantizeLinear' for o in n.output}
    for head in heads:
        node = nodes.get(head)
        if node is None:
            raise RuntimeError(f'head node {head} is missing from the quantised graph')
        touched = [i for i in node.input[1:] if i in dequantised]
        if touched and node.op_type in {'Conv', 'Gemm', 'MatMul'}:
            raise RuntimeError(f'head node {head} ({node.op_type}) reads quantised {touched}')


def quantize_int8(
    onnx_in: Path,
    onnx_out: Path,
    *,
    name: str,
    spec: dict[str, Any],
    fill: int,
    photos: Sequence[Path],
    quantize: Quantize | None = None,
) -> Path:
    """Write the INT8 Q/DQ graph of ``onnx_in`` to ``onnx_out`` and check its head is FP32.

    ``quantize`` is ``modelopt.onnx.quantization.quantize`` (imported here: ModelOpt is in the
    export image only) unless a test passes a stand-in.
    """
    if quantize is None:
        from modelopt.onnx.quantization import quantize as modelopt_quantize

        quantize = modelopt_quantize
    model = onnx.load(str(onnx_in))
    initializers = {i.name for i in model.graph.initializer}
    (input_name,) = [i.name for i in model.graph.input if i.name not in initializers]
    heads = head_node_names(name, model)
    logger.info(f'INT8 {name}: {len(photos)} calibration photos, {len(heads)} head nodes kept FP32')
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    quantize(
        str(onnx_in),
        quantize_mode='int8',
        calibration_data={input_name: calibration_array(photos, spec, fill)},
        nodes_to_exclude=heads,
        output_path=str(onnx_out),
        high_precision_dtype='fp32',
    )
    check_quantised(onnx.load(str(onnx_out)), heads)
    return onnx_out
