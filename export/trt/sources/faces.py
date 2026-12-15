"""The face networks: the ONNX of the pinned source, the cut, the row layout, the identity proof.

Both networks are cut at their own output, because the frame engine's tail after them is nothing but a read
(plan 09 sections 3.2 and 5, card T6): the ``rust`` executor's programs end in the raw heads and the raw
embedding, and the decode, the suppression, the alignment and the embedding's normalisation are host Rust in
``frame_engine``. So each engine writes the one buffer the lowered program writes.

* **SCRFD** (``scrfd_10g_bnkps``): one output ``cells``, ``[batch][cells][anchors * 15]``. A cell holds the scores
  of its anchors, then their box distances (four each), then their keypoints (ten each), the stride-8 level's
  cells first, then stride 16, then stride 32, ``y * W + x`` within a level: the rows of
  ``faces_rs::scrfd::lower``'s output buffer, so the compact rows-above read and ``Heads::split`` read the engine's
  rows as they read the program's. The source graph's nine outputs (``[batch][H * W * anchors][1 | 4 | 10]``,
  anchors ordered row, column, anchor of the cell) are reshaped to ``[batch][H * W][anchors * c]`` (a pure
  reshape: the anchor index varies fastest) and joined on the channel axis, then the three levels on the row axis.
* **ArcFace** (``arcface_w600k_r50``): one output ``embedding``, ``[batch][1][E]``, the raw embedding. Its one
  ``level`` is the input's own side (``H / 112 * W / 112 = 1`` row), which is how ``engine.json`` states a row
  count that no stride divides.

The source is the pinned insightface ONNX in either form (the original, with a batch of one, flat ``[anchors,
c]`` outputs and a free input size, or the engine's batched one). The converter's graph walk
(``weights.scrfd.load_source``, ``weights.arcface.load_source``) is run on it, so a graph that is not the
architecture is refused here too, and it names the cut tensors. Dimensions the exports fix by accident (the
batch of one, a ``640`` input side, the anchor counts) are made free: the profiles of the build set them.

The identity proof runs ONNX Runtime on the cut graph against the converters' NumPy forward of
``model.safetensors``, on the converters' public images, at the converters' bar, in the layout above: a wrong
level order, a wrong interleave or other weights fails here. Docs read: ONNX 1.21 IR (``Reshape``: ``0`` copies
the input's dimension, ``-1`` infers one; ``Concat`` ``axis``), ONNX Runtime 1.30 ``InferenceSession``,
insightface ``detection/scrfd`` and ``recognition/arcface_torch`` (the input normalisations).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
import scrfd_onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file
from weights import arcface, arcface_numpy, common, reference, scrfd, scrfd_numpy

from src.utils.http_download import sha256_file
from trt.onnx_cut import CutError, CutTensor, Prepared
from trt.sources.yolo import IdentityError


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__all__ = [
    'ARCHITECTURES',
    'FAMILY',
    'IdentityError',
    'Prepared',
    'output_rows',
    'prepare',
    'prove_identity',
]

FAMILY = 'faces'
#: ``model.json``'s ``architecture`` of the two networks.
ARCHITECTURES = frozenset({'scrfd', 'iresnet'})
FLOAT32 = 'float32'
#: What the source graphs expect their float input to be: ``(v - mean) / std`` of the 0..255 pixel, written in
#: units of 255 as ``uint8_input.add_prefix`` takes them (insightface ``SCRFD`` ``(v - 127.5) / 128``,
#: ``ArcFaceONNX`` ``(v - 127.5) / 127.5``).
SCRFD_MEAN, SCRFD_STD = (0.5,) * 3, (128 / 255,) * 3
ARCFACE_MEAN, ARCFACE_STD = (0.5,) * 3, (0.5,) * 3
CELLS = 'cells'
EMBEDDING = 'embedding'
_PER_ANCHOR = (('score', 1), ('bbox', 4), ('kps', 10))


def _input_name(model: onnx.ModelProto) -> str:
    initializers = {t.name for t in model.graph.initializer}
    (name,) = [i.name for i in model.graph.input if i.name not in initializers]
    return name


def _free_input(model: onnx.ModelProto) -> str:
    """Replace the image input with ``[batch, 3, height, width]`` (every side free) and drop the shapes the export
    recorded for the intermediate tensors, which belong to the sizes it was traced at. Returns the input's name."""
    name = _input_name(model)
    index = next(i for i, v in enumerate(model.graph.input) if v.name == name)
    del model.graph.input[index]
    model.graph.input.insert(
        index,
        helper.make_tensor_value_info(name, TensorProto.FLOAT, ['batch', 3, 'height', 'width']),
    )
    del model.graph.value_info[:]
    return name


def _set_outputs(model: onnx.ModelProto, name: str, width: int, rows: str | int) -> None:
    del model.graph.output[:]
    model.graph.output.append(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, ['batch', rows, width])
    )


def _reshape(model: onnx.ModelProto, src: str, shape: list[int], dst: str) -> str:
    initializer = numpy_helper.from_array(np.array(shape, dtype=np.int64), f'{dst}/shape')
    model.graph.initializer.append(initializer)
    model.graph.node.append(
        helper.make_node('Reshape', [src, initializer.name], [dst], name=f'{dst}/Reshape')
    )
    return dst


def _batched(checkpoint: Path, work: Path) -> Path:
    """The engine's batched form of the detector's source: the original (flat outputs) is made batched by the
    export's own step (``scrfd_onnx.make_batch_dynamic``), a batched one is used as it is."""
    model = onnx.load(str(checkpoint), load_external_data=False)
    if len(model.graph.output[0].type.tensor_type.shape.dim) == 3:
        return checkpoint
    return scrfd_onnx.make_batch_dynamic(checkpoint, work / 'batched.onnx')


def _prepare_detector(folder: Path, checkpoint: Path, work: Path, size: int) -> Prepared:
    manifest = common.require_loadable(folder)
    anchors = int(manifest.spec['head']['anchors'])
    batched = _batched(checkpoint, work)
    loaded = scrfd.load_source(batched, batched.as_uri())
    model = onnx.load(str(batched))
    input_name = _free_input(model)
    parts = []
    sources = []
    for stride in scrfd_numpy.STRIDES:
        level = []
        for kind, per in _PER_ANCHOR:
            tensor = loaded.cuts[f'{kind}_{stride}']
            sources.append(tensor)
            level.append(
                _reshape(model, tensor, [0, -1, anchors * per], f'{CELLS}/{kind}_{stride}')
            )
        joined = f'{CELLS}/level_{stride}'
        model.graph.node.append(
            helper.make_node('Concat', level, [joined], name=f'{joined}/Concat', axis=2)
        )
        parts.append(joined)
    model.graph.node.append(
        helper.make_node('Concat', parts, [CELLS], name=f'{CELLS}/Concat', axis=1)
    )
    width = 15 * anchors
    _set_outputs(model, CELLS, width, 'cells')
    cut_path = work / 'cut.onnx'
    onnx.checker.check_model(model)
    onnx.save(model, str(cut_path))
    cut = CutTensor(
        CELLS,
        CELLS,
        (-1, -1, width),
        FLOAT32,
        layout='nrc',
        role=CELLS,
        levels=tuple(scrfd_numpy.STRIDES),
        sources=tuple(sources),
    )
    prove_identity(cut_path, [cut], folder, size)
    return Prepared(
        cut_path,
        input_name,
        (cut,),
        sha256_file(cut_path),
        int(manifest.input_shape[-1]),
        mean=SCRFD_MEAN,
        std=SCRFD_STD,
        calibrate=scrfd_calibration,
    )


def _prepare_recogniser(folder: Path, checkpoint: Path, work: Path, size: int) -> Prepared:
    manifest = common.require_loadable(folder)
    width = int(manifest.spec['embedding'])
    loaded = arcface.load_source(checkpoint, checkpoint.as_uri())
    model = onnx.load(str(checkpoint))
    input_name = _free_input(model)
    source = loaded.cuts['output']
    _reshape(model, source, [0, 1, width], EMBEDDING)
    _set_outputs(model, EMBEDDING, width, 1)
    cut_path = work / 'cut.onnx'
    onnx.checker.check_model(model)
    onnx.save(model, str(cut_path))
    side = int(manifest.input_shape[-1])
    cut = CutTensor(
        EMBEDDING,
        EMBEDDING,
        (-1, 1, width),
        FLOAT32,
        layout='nrc',
        role=EMBEDDING,
        levels=(side,),
        sources=(source,),
    )
    prove_identity(cut_path, [cut], folder, size)
    return Prepared(
        cut_path,
        input_name,
        (cut,),
        sha256_file(cut_path),
        side,
        mean=ARCFACE_MEAN,
        std=ARCFACE_STD,
        calibrate=arcface_calibration,
    )


def prepare(
    folder: Path,
    checkpoint: Path,
    work: Path,
    shapes: Sequence[tuple[int, int]],
    *,
    identity_size: int | None = None,
) -> Prepared:
    """Cut and prove ``checkpoint`` as the weights of the face network in ``folder`` (``shapes`` are the profiles'
    input shapes: both graphs are free in them, so they are not read).

    ``identity_size`` is the side of the images the identity proof runs on (the manifest's own by default; a test
    of a tiny network names its own).

    Raises:
        CutError: The network is not SCRFD or ArcFace, or the graph is not its architecture.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    del shapes
    manifest = common.require_loadable(folder)
    work.mkdir(parents=True, exist_ok=True)
    side = identity_size or int(manifest.input_shape[-1])
    try:
        if manifest.architecture == 'scrfd':
            return _prepare_detector(folder, checkpoint, work, side)
        if manifest.architecture == 'iresnet':
            return _prepare_recogniser(folder, checkpoint, work, side)
    except common.ConversionError as exc:
        raise CutError(f'{checkpoint}: {exc}') from exc
    raise CutError(f'{folder}: architecture {manifest.architecture!r} is not a face network')


def output_rows(prepared: Prepared, output: CutTensor, shape: tuple[int, int]) -> int:
    """Rows of ``output`` at the input ``shape``: the cells of its levels (the recogniser's one level is the
    input's own side, so its one embedding is one row at the side)."""
    del prepared
    height, width = shape
    return sum((height // stride) * (width // stride) for stride in output.levels)


def _cells_of(heads: dict[str, np.ndarray], levels: Sequence[int], anchors: int) -> np.ndarray:
    """The NumPy forward's nine heads as the cut's rows: ``[B][cells][anchors * 15]``, the levels in ``levels``'
    order, each cell's scores, then box distances, then keypoints."""
    rows = []
    for stride in levels:
        batch = heads[f'score_{stride}'].shape[0]
        rows.append(
            np.concatenate(
                [
                    heads[f'{kind}_{stride}'].reshape(batch, -1, anchors * per)
                    for kind, per in _PER_ANCHOR
                ],
                axis=2,
            )
        )
    return np.concatenate(rows, axis=1)


def prove_identity(
    cut_path: Path, cuts: Sequence[CutTensor], folder: Path, size: int
) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights, in the layout the engine
    writes (module docs), on the converters' public images letterboxed or cropped to ``size``.

    Raises:
        IdentityError: An output differs from the NumPy forward by more than ``reference.RTOL``.
    """
    import onnxruntime as ort

    manifest = common.require_loadable(folder)
    (cut,) = cuts
    tensors = load_file(str(folder / common.MODEL_FILE))
    session = ort.InferenceSession(str(cut_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    forward: scrfd_numpy.ScrfdNumpy | arcface_numpy.ArcfaceNumpy
    if manifest.architecture == 'scrfd':
        forward = scrfd_numpy.ScrfdNumpy(manifest.spec, tensors)
        images, divisor = scrfd.public_images(size), 128.0
    else:
        forward = arcface_numpy.ArcfaceNumpy(manifest.spec, tensors)
        images, divisor = arcface.public_faces(size), 127.5
    for photo, image in images.items():
        mine = forward.run(image)
        if manifest.architecture == 'scrfd':
            expected[photo] = _cells_of(mine, cut.levels, int(manifest.spec['head']['anchors']))
        else:
            expected[photo] = mine['output'][:, None, :]
        scaled = ((image.astype(np.float32) - np.float32(127.5)) / np.float32(divisor)).astype(
            np.float32
        )
        (actual[photo],) = session.run([cut.tensor], {input_name: scaled})
    try:
        return reference.compare_final_outputs(expected, actual)
    except reference.ReferenceMismatchError as exc:
        raise IdentityError(
            f'{cut_path}: the cut graph is not the weights of {folder}: {exc}'
        ) from exc


def _fit_top_left(bgr: np.ndarray, size: int) -> np.ndarray:
    """``bgr`` scaled to fit ``size`` x ``size`` and placed at the top left, the rest zero (insightface's detector
    input)."""
    import cv2

    scale = size / max(bgr.shape[:2])
    height, width = max(1, round(bgr.shape[0] * scale)), max(1, round(bgr.shape[1] * scale))
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:height, :width] = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    return canvas


def _centre_square(bgr: np.ndarray, size: int) -> np.ndarray:
    import cv2

    side = min(bgr.shape[:2])
    top, left = (bgr.shape[0] - side) // 2, (bgr.shape[1] - side) // 2
    return cv2.resize(
        bgr[top : top + side, left : left + side], (size, size), interpolation=cv2.INTER_AREA
    )


def _planes(images: Sequence[np.ndarray], divisor: float) -> np.ndarray:
    rgb = np.stack([np.ascontiguousarray(i[:, :, ::-1].transpose(2, 0, 1)) for i in images])
    return ((rgb.astype(np.float32) - np.float32(127.5)) / np.float32(divisor)).astype(np.float32)


def scrfd_calibration(photos: Sequence[np.ndarray], size: int) -> np.ndarray:
    """The calibration photos as the detector's source graph reads them: fitted to ``size`` at the top left,
    ``(v - 127.5) / 128``, float32 ``[N, 3, size, size]`` RGB."""
    return _planes([_fit_top_left(p, size) for p in photos], 128.0)


def arcface_calibration(photos: Sequence[np.ndarray], size: int) -> np.ndarray:
    """The calibration photos as the recogniser's source graph reads them: the middle square scaled to ``size``,
    ``(v - 127.5) / 127.5``, float32 ``[N, 3, size, size]`` RGB. A photo is not an aligned face; AutoCast decides
    from the range of each node's values, and a value a face would push past FP16 is caught at run time by the
    guard of the trunk session (plan 09 section 3.4)."""
    return _planes([_centre_square(p, size) for p in photos], 127.5)
