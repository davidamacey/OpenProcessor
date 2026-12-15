"""The plate line reader: the published ONNX is the source; the engine answers the per-slot probabilities.

The source graph (``cct-s-v2-global-model`` of ``fast-plate-ocr``, ``export/plate_reader_source.py``) reads a
``uint8`` NHWC batch ``[N, H, W, 3]`` with the cast and the ``1/255`` scale inside, and answers ``plate``
``[N, slots, classes]`` (softmax inside) and a ``region`` it does not need. The frame kernels write planar RGB, so
the cut graph takes planes in ``0..1`` (what the engine's ``uint8`` prefix produces), scales them back to ``0..255``
and transposes to NHWC in front of the source graph's own cast, and ends at ``plate``: the frame engine's reader
takes the best class of each slot itself (``PlateForward``). The v0.7.0 build did the same wrapping
(its ``wrap_graph``, at git tag v0.7.0) and put an arg-max in the graph, which the frame engine's reader replaces.

Docs read: ``export/plate_reader_source.py`` (``EXPECTED_CONFIG``, the model's input and output names);
ONNX 1.21 ``Transpose``, ``Mul``; ``export/weights/plate_reader_numpy.py`` (``CctNumpy``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file
from weights import common, plate_reader_numpy, public_images

from src.utils.http_download import sha256_file
from trt.onnx_cut import CutError, Prepared
from trt.sources import single
from trt.sources.single import IdentityError


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from trt.onnx_cut import CutTensor

FAMILY = 'plate'
ROLE = 'slots'
ARCHITECTURE = 'cct'
INPUT = 'planes'
SOURCE_PLATE_OUTPUT = 'plate'

__all__ = [
    'FAMILY',
    'IdentityError',
    'calibration_input',
    'output_rows',
    'prepare',
    'prove_identity',
]


def wrap_graph(checkpoint: Path, wrapped: Path) -> tuple[int, int, int, int]:
    """Write ``wrapped``: the source graph behind planar float input ``planes`` ``[batch, 3, H, W]`` (``0..1``),
    ending at ``plate``. Returns ``(height, width, slots, classes)`` read from the graph.

    Raises:
        CutError: The graph is not the reader this build was written for (input or output names, input type or
            shape).
    """
    model = onnx.load(str(checkpoint), load_external_data=False)
    graph = model.graph
    if len(graph.input) != 1 or SOURCE_PLATE_OUTPUT not in [o.name for o in graph.output]:
        raise CutError(
            f'{checkpoint}: inputs {[i.name for i in graph.input]}, no output {SOURCE_PLATE_OUTPUT}'
        )
    source = graph.input[0]
    dims = [d.dim_value for d in source.type.tensor_type.shape.dim]
    if (
        source.type.tensor_type.elem_type != TensorProto.UINT8
        or len(dims) != 4
        or dims[3] != 3
        or 0 in dims[1:]
    ):
        raise CutError(f'{checkpoint}: the input is not uint8 [N, H, W, 3]: {dims}')
    height, width = dims[1], dims[2]
    plate = next(o for o in graph.output if o.name == SOURCE_PLATE_OUTPUT)
    out_dims = [d.dim_value for d in plate.type.tensor_type.shape.dim]
    if len(out_dims) != 3 or 0 in out_dims[1:]:
        raise CutError(
            f'{checkpoint}: the {SOURCE_PLATE_OUTPUT} output is {out_dims}, not [N, slots, classes]'
        )
    scale = numpy_helper.from_array(np.array(255.0, dtype=np.float32), f'{INPUT}/scale')
    nodes = [
        helper.make_node('Mul', [INPUT, scale.name], [f'{INPUT}/bytes'], name=f'{INPUT}/Mul'),
        helper.make_node(
            'Transpose',
            [f'{INPUT}/bytes'],
            [source.name],
            perm=[0, 2, 3, 1],
            name=f'{INPUT}/Transpose',
        ),
        *graph.node,
    ]
    graph.input.remove(source)
    graph.input.append(
        helper.make_tensor_value_info(INPUT, TensorProto.FLOAT, ['batch', 3, height, width])
    )
    graph.initializer.append(scale)
    graph.ClearField('node')
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, str(wrapped))
    return height, width, out_dims[1], out_dims[2]


def prepare(
    folder: Path, checkpoint: Path, work: Path, shapes: Sequence[tuple[int, int]]
) -> Prepared:
    """Wrap, cut and prove the published ONNX ``checkpoint`` as the weights of the reader in ``folder``.

    Raises:
        CutError: The folder is not the reader, the graph is not the one this build was written for, or the
            shape is not the reader's input.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    manifest = common.require_loadable(folder)
    if manifest.architecture != ARCHITECTURE:
        raise CutError(f'{folder}: architecture {manifest.architecture!r}, not the plate reader')
    work.mkdir(parents=True, exist_ok=True)
    wrapped = work / 'wrapped.onnx'
    height, width, slots, classes = wrap_graph(checkpoint, wrapped)
    if list(shapes) != [(height, width)]:
        raise CutError(f'{folder}: the reader takes {height}x{width}, got {list(shapes)}')
    cut_path = work / 'cut.onnx'
    cut = single.cut_to_rows(
        wrapped, cut_path, INPUT, SOURCE_PLATE_OUTPUT, role=ROLE, rows=slots, channels=classes
    )
    prove_identity(cut_path, folder, manifest.spec, (height, width))
    return Prepared(cut_path, INPUT, (cut,), sha256_file(cut_path), width)


def output_rows(prepared: Prepared, output: CutTensor, shape: tuple[int, int]) -> int:
    """The reader's slots, fixed by the graph."""
    del prepared, shape
    return int(output.shape[1])


def _planes(image_bgr: np.ndarray, height: int, width: int) -> np.ndarray:
    """A photo stretched to the reader's input as ``uint8`` RGB planes ``[3, H, W]`` (the frame engine's resampler
    stretches too: the config says so)."""
    import cv2

    small = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(small[:, :, ::-1].transpose(2, 0, 1))


def prove_identity(
    cut_path: Path, folder: Path, spec: dict[str, Any], hw: tuple[int, int]
) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights, on the converters' public
    photos stretched to the reader's input, at the converters' bar.

    Raises:
        IdentityError: A slot's probabilities differ by more than ``reference.RTOL``.
    """
    tensors = load_file(str(folder / common.MODEL_FILE))
    forward = plate_reader_numpy.CctNumpy(spec, tensors)
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    for key, bgr in public_images.load_bgr().items():
        image = _planes(bgr, *hw)
        expected[key] = forward.run(image)['plate'][None]
        x = image.astype(np.float32) / np.float32(255.0)
        actual[key] = next(iter(single.run_cut(cut_path, {INPUT: x[None]}).values()))
    return single.prove(expected, actual, cut_path)


def calibration_input(photos: Sequence[np.ndarray], prepared: Prepared) -> np.ndarray:
    """The calibration photos (``uint8`` BGR) stretched to the reader's input: float32 ``[N, 3, H, W]`` RGB in
    ``0..1`` (the cut graph's own input; its height and width are the graph's)."""
    dims = (
        onnx.load(str(prepared.onnx_path), load_external_data=False)
        .graph.input[0]
        .type.tensor_type.shape.dim
    )
    height, width = dims[2].dim_value, dims[3].dim_value
    return np.stack(
        [_planes(photo, height, width).astype(np.float32) / np.float32(255.0) for photo in photos]
    )
