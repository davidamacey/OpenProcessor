"""YOLO detectors: the ONNX of the pinned checkpoint, the cut at the head's convolutions, the identity proof.

The trunk of an Ultralytics detector ends at the per-level box and class maps of its head (the last
convolution of each ``cv2`` and ``cv3`` branch, or of ``one2one_cv2`` and ``one2one_cv3`` for YOLO26); the
frame engine's own kernels decode, select and suppress (plan 09 section 3.2). The branch names, the number of
levels, ``reg_max`` and the class count are read from ``model.json``'s ``spec`` (written by
``weights/yolo_spec.py``); nothing is copied from it.

Steps (plan 09 section 4.1): export the pinned ``.pt`` with Ultralytics (``format=onnx, dynamic=True, nms=False``,
the v0.7.0 recipe minus the unrolled NMS that the cut removes), find the cut tensors by the head's node names,
extract the sub-graph, and prove that it carries the same weights as ``model.safetensors``: ONNX Runtime on the
cut graph against the NumPy forward of ``weights/yolo_numpy.py`` at the cut, on the converters' two public
photos, at the converters' bar. A mismatch writes no engine.

Docs read: Ultralytics 8.4.220 export (``YOLO.export``: ``format``, ``imgsz``, ``dynamic``, ``simplify``,
``nms``, ``device``); ONNX Runtime 1.30 ``InferenceSession``; ``export/weights/yolo_numpy.py`` (``head.boxes``
and ``head.scores`` are the branches' maps flattened level after level).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from safetensors.numpy import load_file
from weights import common, reference, yolo, yolo_numpy

from trt import onnx_cut
from trt.onnx_cut import CutError, CutTensor


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

FAMILY = 'yolo'
DETECT_HEADS = frozenset({'Detect'})
FLOAT32 = 'float32'
#: The class branch's last convolution carries a sigmoid in the lowered program (``yolors``
#: ``heads/branches.rs`` ``cls_branch``): its flat buffer holds probabilities, so the engine's class rows do too.
SIGMOID_ROLES = frozenset({'cls'})


class IdentityError(CutError):
    """The cut graph does not carry the weights of ``model.safetensors``."""


@dataclass(frozen=True)
class Prepared:
    """A network ready for the build: the float-input cut graph and the tensors it ends in. ``mean`` and ``std``
    (units of 255) are the scaling the engine's ``uint8`` prefix applies (none: ``v / 255``); ``calibrate`` makes
    the AutoCast calibration data in the graph's own input domain (none: the family's ``calibration_input``)."""

    onnx_path: Path
    input_name: str
    cut: tuple[CutTensor, ...]
    onnx_sha256: str
    size: int
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None
    calibrate: Callable[[Sequence[np.ndarray], int], np.ndarray] | None = None


def export_onnx(checkpoint: Path, work: Path, size: int) -> Path:
    """The Ultralytics ONNX of ``checkpoint`` in ``work`` (the checkpoint is copied: the export writes beside it).
    A checkpoint that is already an ONNX export (a supplied detector) is used as it is."""
    from ultralytics import YOLO

    os.environ.setdefault('YOLO_AUTOINSTALL', 'False')
    work.mkdir(parents=True, exist_ok=True)
    copy = work / checkpoint.name
    shutil.copy2(checkpoint, copy)
    if checkpoint.suffix == '.onnx':
        return copy
    # Ultralytics' CPU export sets CUDA_VISIBLE_DEVICES=-1 in this process, which would blind the TensorRT build
    # that follows; the card choice made before this call is put back
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        return Path(
            YOLO(str(copy)).export(
                format='onnx', imgsz=size, dynamic=True, simplify=True, device='cpu', nms=False
            )
        )
    finally:
        if visible is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = visible


def _node_base(model: onnx.ModelProto) -> str:
    """``/model`` when the export wrapped the network (node names start ``/model/model.<i>/``), else empty."""
    return '/model' if any(n.name.startswith('/model/model.') for n in model.graph.node) else ''


def cut_map(spec: dict[str, Any], model: onnx.ModelProto) -> list[CutTensor]:
    """The per-level maps of a detection head (the last convolution of each box and class branch), box maps level
    by level, then class maps; ``role`` is ``box`` or ``cls`` and ``levels`` the level's stride.

    Raises:
        CutError: The head is not a detection head, or a level's branch does not end in one tensor.
    """
    head = spec['layers'][-1]
    if head['type'] not in DETECT_HEADS:
        raise CutError(f'a {head["type"]} head has no product route; only detection heads are cut')
    attrs = head['attrs']
    base = f'{_node_base(model)}/model.{head["index"]}/'
    out = []
    for kind, branch, channels in (
        ('box', attrs['box_branch'], 4 * attrs['reg_max']),
        ('cls', attrs['cls_branch'], attrs['nc']),
    ):
        for level in range(attrs['nl']):
            tensor = onnx_cut.the_tensor_leaving(model, f'{base}{branch}.{level}/')
            out.append(
                CutTensor(
                    tensor,
                    f'{kind}.{level}',
                    (-1, channels, -1, -1),
                    FLOAT32,
                    role=kind,
                    levels=(int(attrs['strides'][level]),),
                )
            )
    return out


def prepare(folder: Path, checkpoint: Path, work: Path) -> Prepared:
    """Export, cut and prove ``checkpoint`` as the weights of the model in ``folder``.

    Raises:
        CutError: The graph cannot be cut as a detector.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    manifest = common.require_loadable(folder)
    if manifest.task != 'detect':
        raise CutError(f'{folder}: task {manifest.task!r}; only detectors are cut')
    size = int(manifest.input_shape[-1])
    full = export_onnx(checkpoint, work, size)
    proto = onnx.load(str(full), load_external_data=False)
    cuts = cut_map(manifest.spec, proto)
    maps_path, cut_path = work / 'maps.onnx', work / 'cut.onnx'
    input_name = proto.graph.input[0].name
    cut_graph = onnx_cut.extract_cut(full, maps_path, input_name, [c.tensor for c in cuts])
    for c in cuts:
        dtype, _ = onnx_cut.output_description(cut_graph, c.tensor)
        if dtype != FLOAT32:
            raise CutError(f'{c.tensor}: the cut tensor is {dtype}, the tail reads {FLOAT32}')
    rows = onnx_cut.outputs_to_rows(maps_path, cut_path, cuts, sigmoid_roles=SIGMOID_ROLES)
    prove_identity(cut_path, rows, folder, manifest.spec, size)
    return Prepared(cut_path, input_name, tuple(rows), common.sha256_file(cut_path), size)


def prove_identity(
    cut_path: Path, cuts: Sequence[CutTensor], folder: Path, spec: dict[str, Any], size: int
) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights, in the layout the tail reads.

    Each engine output is the flat anchor buffer of one role, ``[B, anchors, C]`` with the levels' rows one after
    another (``y * W + x`` within a level): the box buffer holds the raw box maps, the class buffer their sigmoid.
    The NumPy forward holds ``[B, C, anchors]`` raw maps in the same level order, so it is transposed (and, for the
    classes, passed through ``yolo_numpy.sigmoid``) the same way. A wrong level order or a missing transpose changes
    the numbers, and this is where it is caught.

    Raises:
        IdentityError: A cut map differs from the NumPy forward by more than ``reference.RTOL``.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(cut_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    names = [c.tensor for c in cuts]
    tensors = load_file(str(folder / common.MODEL_FILE))
    forward = yolo_numpy.YoloNumpy(spec, tensors)
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    for photo, image in yolo.public_images(size).items():
        mine = forward.run(image)
        theirs = dict(zip(names, session.run(names, {input_name: image}), strict=True))
        for cut in cuts:
            raw = mine['head.boxes' if cut.role == 'box' else 'head.scores'].transpose(0, 2, 1)
            expected[f'{photo}.{cut.role}'] = (
                yolo_numpy.sigmoid(raw) if cut.role in SIGMOID_ROLES else raw
            )
            actual[f'{photo}.{cut.role}'] = theirs[cut.tensor]
    try:
        return reference.compare_final_outputs(expected, actual)
    except reference.ReferenceMismatchError as exc:
        raise IdentityError(
            f'{cut_path}: the cut graph is not the weights of {folder}: {exc}'
        ) from exc


def calibration_input(photos: Sequence[np.ndarray], size: int) -> np.ndarray:
    """The calibration photos letterboxed to ``size``: float32 ``[N, 3, size, size]`` RGB in 0..1, as the model
    sees a photo before the engine's own ``uint8`` prefix."""
    from ultralytics.data.augment import LetterBox

    letterbox = LetterBox((size, size), auto=False)
    out = []
    for photo in photos:
        boxed: Any = letterbox(image=photo)
        rgb = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        out.append(rgb / np.float32(255.0))
    return np.stack(out)
