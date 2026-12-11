"""Shared steps of the sources whose engine ends in one output: an embedding, a map, a row of class probabilities.

A detector's cut is many per-level maps flattened into two anchor buffers (``sources/yolo.py``); an encoder's is
one tensor, which this module turns into the same ``nrc`` row layout the engine record and the frame engine's
reader expect (``[batch][rows][C]``): an embedding becomes one row (``[batch][1][D]``, before the ``L2Norm`` the
frame engine's tail runs), the detector's probability map ``[batch][1][H][W]`` the rows of its pixels
(``[batch][H * W][1]``, ``y * W + x``), and a recogniser's or a reader's probabilities their own rows. The identity
proof is the same as the detectors': ONNX Runtime on the cut graph against the NumPy forward built from the written
``model.safetensors``, at the converters' bar.

Docs read: ONNX 1.21 operator ``Reshape`` (``0`` copies the input's dimension, ``-1`` is inferred),
``onnx.utils.extract_model``; ONNX Runtime 1.30 ``InferenceSession``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
from onnx import helper, numpy_helper
from weights import reference

from trt import onnx_cut
from trt.onnx_cut import CutError, CutTensor


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

FLOAT32 = 'float32'


class IdentityError(CutError):
    """The cut graph does not carry the weights of ``model.safetensors``."""


def cut_to_rows(
    onnx_in: Path,
    onnx_out: Path,
    input_name: str,
    tensor: str,
    *,
    role: str,
    rows: int | None,
    channels: int,
) -> CutTensor:
    """Write ``onnx_out``: ``onnx_in`` from ``input_name`` to ``tensor``, ending in the output ``<role>_rows``
    ``[batch][rows][channels]``. ``rows`` is a fixed number, or ``None`` when the tensor's own axes after the batch
    are flattened (``[B, 1, H, W]`` becomes ``[B, H * W, 1]``, so ``channels`` is 1); a tensor that already is
    ``[B, rows, channels]`` passes through unchanged.

    Raises:
        CutError: The tensor is not float32, or the cut cannot be made.
    """
    cut = onnx_cut.extract_cut(onnx_in, onnx_out.with_suffix('.cut.onnx'), input_name, [tensor])
    dtype, dims = onnx_cut.output_description(cut, tensor)
    if dtype != FLOAT32:
        raise CutError(f'{tensor}: the cut tensor is {dtype}, the tail reads {FLOAT32}')
    name = f'{role}_rows'
    already = len(dims) == 3 and dims[2] == channels
    if already and rows is None:
        node = helper.make_node('Identity', [tensor], [name], name=f'{name}/Identity')
        extra: list[onnx.TensorProto] = []
    else:
        shape = numpy_helper.from_array(
            np.array([0, -1 if rows is None else rows, channels], dtype=np.int64), f'{name}/shape'
        )
        node = helper.make_node('Reshape', [tensor, shape.name], [name], name=f'{name}/Reshape')
        extra = [shape]
    cut.graph.initializer.extend(extra)
    cut.graph.node.append(node)
    del cut.graph.output[:]
    cut.graph.output.append(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [None, rows, channels])
    )
    onnx.checker.check_model(cut)
    onnx.save(cut, str(onnx_out))
    return CutTensor(
        name,
        role,
        (-1, -1 if rows is None else rows, channels),
        FLOAT32,
        layout='nrc',
        role=role,
        levels=(1,),
        sources=(tensor,),
    )


def run_cut(cut_path: Path, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """ONNX Runtime (CPU) on the cut graph: every output by name."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(cut_path), providers=['CPUExecutionProvider'])
    names = [o.name for o in session.get_outputs()]
    return dict(zip(names, session.run(names, dict(feeds)), strict=True))


def prove(
    expected: Mapping[str, np.ndarray], actual: Mapping[str, np.ndarray], where: object
) -> dict[str, float]:
    """The cut graph's outputs against the NumPy forward's, at the converters' bar.

    Raises:
        IdentityError: A value differs by more than ``reference.RTOL``, or the shapes differ.
    """
    try:
        return reference.compare_final_outputs(expected, actual)
    except reference.ReferenceMismatchError as exc:
        raise IdentityError(
            f'{where}: the cut graph is not the weights of its folder: {exc}'
        ) from exc


def rows_resolved(cut_path: Path, input_name: str, shape: Sequence[int]) -> int:
    """The rows the cut graph's one output has for an input of ``shape`` (``[1, 3, H, W]``), read by running it on
    zeros: an engine's resolved output shape is held to this number."""
    out = next(iter(run_cut(cut_path, {input_name: np.zeros(shape, dtype=np.float32)}).values()))
    return int(out.shape[1])
