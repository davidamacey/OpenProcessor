"""PP-OCRv6 medium detector and recogniser: the published ONNX is the source; the cut is its output.

Unlike the other families the pinned checkpoint already is an ONNX graph (``PaddlePaddle/PP-OCRv6_medium_*_onnx``),
so nothing is exported: the graph is cut at its one output and proved against the NumPy forward of
``weights/ppocr_numpy.py``. No tail runs after the network on the card (plan 09 section 3.2: the DB box
extraction and the CTC reading stay host Rust), so the engine's outputs are the frame engine's own rows:

- the detector's probability map ``[batch][1][H][W]`` becomes the rows of its pixels, ``[batch][H * W][1]``
  (``y * W + x``), role ``map``;
- the recogniser's softmax ``[batch][T][classes]`` is its own rows, role ``probabilities``.

The engine takes the planar ``uint8`` BGR the frame kernels write; the networks' own normalisation is the prefix
(``weights.ppocr.INPUT``: ImageNet mean and std for the detector, ``(v / 255 - 0.5) / 0.5`` for the recogniser).
One profile per input shape; the engine serves the buckets it was built for and refuses any other.

Docs read: PaddleOCR PP-OCRv6 ``inference.yml`` (``NormalizeImage``, BGR order) as recorded in
``weights/ppocr.py``; ONNX 1.21 ``Reshape``; ONNX Runtime 1.30.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np
import onnx
from safetensors.numpy import load_file
from weights import common, ppocr as ppocr_weights, ppocr_numpy

from src.utils.http_download import sha256_file
from trt.onnx_cut import CutError, Prepared
from trt.sources import single
from trt.sources.single import IdentityError


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from trt.onnx_cut import CutTensor

FAMILY = 'ocr'
KINDS = {'ppocr_det': 'det', 'ppocr_rec': 'rec'}
ROLES = {'det': 'map', 'rec': 'probabilities'}
REC_HEIGHT = ppocr_weights.REC_HEIGHT

__all__ = [
    'FAMILY',
    'IdentityError',
    'calibration_input',
    'output_rows',
    'prepare',
    'prove_identity',
]


def _kind(folder: Path) -> tuple[str, common.ModelManifest]:
    manifest = common.require_loadable(folder)
    kind = KINDS.get(manifest.architecture)
    if kind is None:
        raise CutError(f'{folder}: architecture {manifest.architecture!r} is not a PP-OCR network')
    return kind, manifest


def prepare(
    folder: Path, checkpoint: Path, work: Path, shapes: Sequence[tuple[int, int]]
) -> Prepared:
    """Cut the published ONNX ``checkpoint`` at its output and prove it carries the weights in ``folder``.

    Raises:
        CutError: The folder is not a PP-OCR network, a shape is not one the network serves, or the graph has
            not one input and one output.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    kind, manifest = _kind(folder)
    if kind == 'rec' and any(h != REC_HEIGHT for h, _ in shapes):
        raise CutError(f'{folder}: the recogniser is {REC_HEIGHT} rows high, got {list(shapes)}')
    proto = onnx.load(str(checkpoint), load_external_data=False)
    if len(proto.graph.input) != 1 or len(proto.graph.output) != 1:
        raise CutError(
            f'{checkpoint}: {len(proto.graph.input)} inputs and {len(proto.graph.output)} outputs'
        )
    input_name, tensor = proto.graph.input[0].name, proto.graph.output[0].name
    channels = 1 if kind == 'det' else _classes(proto, manifest)
    cut_path = work / 'cut.onnx'
    work.mkdir(parents=True, exist_ok=True)
    cut = single.cut_to_rows(
        checkpoint, cut_path, input_name, tensor, role=ROLES[kind], rows=None, channels=channels
    )
    mean = _triple(ppocr_weights.INPUT[kind]['mean'])
    std = _triple(ppocr_weights.INPUT[kind]['std'])
    prove_identity(cut_path, folder, kind, manifest.spec, input_name)
    size = shapes[0][1] if kind == 'rec' else shapes[0][0]
    return Prepared(
        cut_path,
        input_name,
        (cut,),
        sha256_file(cut_path),
        size,
        mean,
        std,
    )


def _triple(values: Sequence[float]) -> tuple[float, float, float]:
    first, second, third = values
    return (first, second, third)


def _classes(proto: onnx.ModelProto, manifest: common.ModelManifest) -> int:
    """The recogniser's class count: the output's own last axis, else the manifest's."""
    dims = proto.graph.output[0].type.tensor_type.shape.dim
    last = dims[-1].dim_value if dims and dims[-1].HasField('dim_value') else 0
    return int(last or manifest.num_classes)


@functools.lru_cache(maxsize=64)
def _recognised_rows(cut_path: Path, input_name: str, width: int) -> int:
    return single.rows_resolved(cut_path, input_name, (1, 3, REC_HEIGHT, width))


def output_rows(prepared: Prepared, output: CutTensor, shape: tuple[int, int]) -> int:
    """Rows of the output at an input shape: the detector's pixels, the recogniser's time steps (read by running
    the cut graph, so the engine is held to the graph's own arithmetic)."""
    height, width = shape
    if output.role == ROLES['det']:
        return height * width
    return _recognised_rows(prepared.onnx_path, prepared.input_name, width)


def prove_identity(
    cut_path: Path, folder: Path, kind: str, spec: dict[str, object], input_name: str
) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights, on the converters' two
    synthetic inputs (the networks need inputs, not a benchmark), at the converters' bar.

    Raises:
        IdentityError: An output differs by more than ``reference.RTOL``.
    """
    tensors = load_file(str(folder / common.MODEL_FILE))
    forward = ppocr_numpy.det_forward if kind == 'det' else ppocr_numpy.rec_forward
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    for key, image in ppocr_weights.synthetic_inputs(kind).items():
        x = ppocr_weights.normalise(kind, image)
        mine = forward(tensors, spec, x)
        rows = next(iter(single.run_cut(cut_path, {input_name: x}).values()))
        if kind == 'det':
            expected[key] = mine['map'].reshape(1, -1, 1)
            actual[key] = rows
        else:
            expected[key] = mine['probabilities'][None]
            actual[key] = rows
    return single.prove(expected, actual, cut_path)


def calibration_input(photos: Sequence[np.ndarray], prepared: Prepared) -> np.ndarray:
    """The calibration photos (``uint8`` BGR) as ``v / 255`` planes, BGR as the networks read them: the detector's
    whole photos resized to ``size`` x ``size`` (a multiple of 32), the recogniser's strips resized to 48 x
    ``size`` (the build applies the networks' own mean and std)."""
    import cv2

    size = prepared.size
    height = REC_HEIGHT if prepared.cut[0].role == ROLES['rec'] else size
    out = []
    for photo in photos:
        small = cv2.resize(photo, (size, height), interpolation=cv2.INTER_AREA)
        out.append(np.ascontiguousarray(small.transpose(2, 0, 1), dtype=np.float32))
    return np.stack(out) / np.float32(255.0)
