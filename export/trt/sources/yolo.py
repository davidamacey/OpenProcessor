"""YOLO detectors, pose, oriented-box, classification and segmentation models: the ONNX of the pinned checkpoint,
the cut at the head's last layers, the identity proof.

The trunk of an Ultralytics detector ends at the per-level box and class maps of its head (the last
convolution of each ``cv2`` and ``cv3`` branch, or of ``one2one_cv2`` and ``one2one_cv3`` for YOLO26); a pose
head adds its per-level key-point maps (``cv4``; YOLO26's ``one2one_cv4_kpts``) and an oriented-box head its
per-level angle maps (``cv4``; YOLO26's ``one2one_cv4``), raw: the engine's decode applies the model's angle
form. A segmentation head adds its per-level mask-coefficient maps (``cv4``; YOLO26's ``one2one_cv4``) and the
output of its prototype module (``proto``), after that module's last activation. A classifier's trunk ends at
its logits, after the linear layer and before the softmax, one row for each image, padded as the lowered
program pads them. The frame engine's own kernels decode, select and suppress, and take a classifier's softmax
(plan 09 section 3.2). Each kind of map is one *role* of the engine's outputs (``box``, ``cls``, ``kpt``,
``angle``, ``coef``, ``proto``, ``logits``), by which a reader binds the buffer it fills. The branch names, the
number of levels, ``reg_max``, the class count and the key-point shape are read from ``model.json``'s ``spec``
(written by ``weights/yolo_spec.py``); nothing is copied from it.

Steps (plan 09 section 4.1): export the pinned ``.pt`` with Ultralytics (``format=onnx, dynamic=True, nms=False``,
the v0.7.0 recipe minus the unrolled NMS that the cut removes), find the cut tensors by the head's node names,
extract the sub-graph, and prove that it carries the same weights as ``model.safetensors``: ONNX Runtime on the
cut graph against the NumPy forward of ``weights/yolo_numpy.py`` at the cut, on the converters' two public
photos, at the converters' bar. A mismatch writes no engine.

Docs read: Ultralytics 8.4.220 export (``YOLO.export``: ``format``, ``imgsz``, ``dynamic``, ``simplify``,
``nms``, ``device``); ONNX Runtime 1.30 ``InferenceSession``; ``export/weights/yolo_numpy.py`` (``head.boxes``,
``head.scores``, ``head.kpts`` and ``head.angle_branch`` are the branches' maps flattened level after level).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from safetensors.numpy import load_file
from weights import common, reference, yolo, yolo_numpy

from src.utils.http_download import sha256_file
from trt import onnx_cut
from trt.onnx_cut import CutError, CutTensor, Prepared


if TYPE_CHECKING:
    from collections.abc import Sequence

FAMILY = 'yolo'
DETECT_HEADS = frozenset({'Detect'})
#: Heads whose cut adds the key-point maps (role ``kpt``) to a detection head's two.
POSE_HEADS = frozenset({'Pose', 'Pose26'})
#: Heads whose cut adds the angle maps (role ``angle``) to a detection head's two.
OBB_HEADS = frozenset({'OBB', 'OBB26'})
#: Heads whose cut adds the mask-coefficient maps (role ``coef``) and the prototypes (role ``proto``).
SEGMENT_HEADS = frozenset({'Segment', 'Segment26'})
#: The prototype module doubles the first level once (its one transposed convolution), so its stride is that
#: level's divided by this.
PROTO_UPSAMPLE = 2
#: Heads cut after their linear layer: one output, the role ``logits``.
CLASSIFY_HEADS = frozenset({'Classify'})
#: The ``model.json`` tasks of the heads above.
CUT_TASKS = frozenset({'detect', 'pose', 'obb', 'classify', 'segment'})
#: The raw map of the NumPy forward that the buffer of each role is proved against. ``head.angle`` is not the one:
#: ``OBB`` has shifted it already.
NUMPY_MAPS = {
    'box': 'head.boxes',
    'cls': 'head.scores',
    'kpt': 'head.kpts',
    'angle': 'head.angle_branch',
    'coef': 'head.coeffs',
    'proto': 'head.protos',
    'logits': 'head.logits',
}
#: A classifier's logits are padded to a multiple of this (``yolors`` ``heads/classify.rs`` ``padded_classes``).
LOGITS_WIDTH_STEP = 4
#: What the padding columns hold: the lowest finite FP16 value. The graph cannot hold the minus infinity of the
#: lowered program (FP16 overflows to it), and the tail's ``exp(x - max)`` of this is zero all the same.
LOGITS_PADDING = float(np.finfo(np.float16).min)
FLOAT32 = 'float32'
#: The class branch's last convolution carries a sigmoid in the lowered program (``yolors``
#: ``heads/branches.rs`` ``cls_branch``): its flat buffer holds probabilities, so the engine's class rows do too.
SIGMOID_ROLES = frozenset({'cls'})


#: How far ONNX Runtime's float32 ``Sigmoid`` may be from the exact one, as an absolute probability: four times
#: ``2**-23``. Measured on YOLO26n and YOLO11s at 640 px over both public photos and class biases 0 to 12 lower: 1.1e-7
#: to 1.8e-7, whatever the scores are. It is a rounding error of the operator, so it does not shrink with the scores: relative to
#: the best score of a photo a detector finds nothing on (under 1e-3) it alone is above ``reference.RTOL``. The weights
#: are therefore compared before the sigmoid, and the sigmoid on its own.
SIGMOID_ATOL = 4 * float(np.finfo(np.float32).eps)


#: The bar of an oriented head's raw angle maps, where every other map is held to ``reference.RTOL``. A figure is
#: relative to the map's largest value, which the angle branch keeps near 1, so the float32 rounding of the network
#: alone passes 1e-4 there. Measured on yolo26s-obb at 1024 px on the CPU over 18 public photos (the gate's two,
#: DOTA v1.5 val, COCO val2017), each the largest: PyTorch float32 against float64 1.7e-4, the cut graph against
#: PyTorch float64 2.0e-4, and what this gate holds (ONNX Runtime against the NumPy float32 forward) 3.0e-4. The bar is
#: twice the last.
ANGLE_RTOL = 6e-4


class IdentityError(CutError):
    """The cut graph does not carry the weights of ``model.safetensors``."""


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


def _head_maps(head: dict[str, Any]) -> list[tuple[str, str, int]]:
    """``(role, branch, channels)`` of every kind of map the tail of ``head`` reads, in cut order."""
    attrs = head['attrs']
    maps = [
        ('box', attrs['box_branch'], 4 * attrs['reg_max']),
        ('cls', attrs['cls_branch'], attrs['nc']),
    ]
    if head['type'] in POSE_HEADS:
        count, dims = attrs['kpt_shape']
        # YOLO26 ends its key points in a 1x1 branch of their own; YOLO11 in the one branch
        maps.append(('kpt', attrs['kpt_tail'] or attrs['kpt_branch'], count * dims))
    elif head['type'] in OBB_HEADS:
        maps.append(('angle', attrs['angle_branch'], attrs['ne']))
    elif head['type'] in SEGMENT_HEADS:
        maps.append(('coef', attrs['mask_branch'], attrs['nm']))
    return maps


def _logits_cut(head: dict[str, Any], model: onnx.ModelProto) -> CutTensor:
    """The linear layer's output of a ``Classify`` head, ``[B, nc]``: one row, so its one level is ``1``."""
    tensor = onnx_cut.the_tensor_leaving(
        model, f'{_node_base(model)}/model.{head["index"]}/linear/'
    )
    return CutTensor(
        tensor,
        'logits',
        (-1, head['attrs']['nc']),
        FLOAT32,
        layout='nc',
        role='logits',
        levels=(1,),
    )


def _proto_cut(head: dict[str, Any], model: onnx.ModelProto) -> CutTensor:
    """The prototypes of a segmentation head, ``[B, nm, H / 4, W / 4]``: what leaves its prototype module."""
    attrs = head['attrs']
    tensor = onnx_cut.the_tensor_leaving(model, f'{_node_base(model)}/model.{head["index"]}/proto/')
    return CutTensor(
        tensor,
        'proto.0',
        (-1, attrs['nm'], -1, -1),
        FLOAT32,
        role='proto',
        levels=(int(attrs['strides'][0]) // PROTO_UPSAMPLE,),
    )


def cut_map(spec: dict[str, Any], model: onnx.ModelProto) -> list[CutTensor]:
    """The outputs a tail reads: a classifier's logits, or the per-level maps of a detection, pose, oriented-box or
    segmentation head (the last convolution of each branch): box maps level by level, then class maps, then a pose
    head's key-point maps, an oriented head's angle maps or a segmentation head's coefficient maps and its one
    prototype map; ``role`` is ``logits``, ``box``, ``cls``, ``kpt``, ``angle``, ``coef`` or ``proto`` and ``levels``
    the level's stride.

    Raises:
        CutError: The head is not one of these, or a branch does not end in one tensor.
    """
    head = spec['layers'][-1]
    if head['type'] in CLASSIFY_HEADS:
        return [_logits_cut(head, model)]
    if head['type'] not in DETECT_HEADS | POSE_HEADS | OBB_HEADS | SEGMENT_HEADS:
        raise CutError(
            f'a {head["type"]} head has no product route; only detection, pose, oriented-box, segmentation and '
            'classification heads are cut'
        )
    attrs = head['attrs']
    base = f'{_node_base(model)}/model.{head["index"]}/'
    out = []
    for role, branch, channels in _head_maps(head):
        for level in range(attrs['nl']):
            tensor = onnx_cut.the_tensor_leaving(model, f'{base}{branch}.{level}/')
            out.append(
                CutTensor(
                    tensor,
                    f'{role}.{level}',
                    (-1, channels, -1, -1),
                    FLOAT32,
                    role=role,
                    levels=(int(attrs['strides'][level]),),
                )
            )
    if head['type'] in SEGMENT_HEADS:
        out.append(_proto_cut(head, model))
    return out


def output_rows(prepared: Prepared, output: CutTensor, shape: tuple[int, int]) -> int:
    """Rows of ``output`` at the input ``shape``: a classifier's one row of logits, else the cells of the levels
    of a flat anchor buffer."""
    del prepared
    if output.role == 'logits':
        return 1
    height, width = shape
    return sum((height // stride) * (width // stride) for stride in output.levels)


def prepare(
    folder: Path, checkpoint: Path, work: Path, shapes: Sequence[tuple[int, int]]
) -> Prepared:
    """Export, cut and prove ``checkpoint`` as the weights of the model in ``folder`` (``shapes`` are the profiles'
    input shapes: a detector's graph is dynamic in them, so they are not read).

    Raises:
        CutError: The model is of no cut task, or its graph cannot be cut as one of it.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    del shapes
    manifest = common.require_loadable(folder)
    if manifest.task not in CUT_TASKS:
        raise CutError(
            f'{folder}: task {manifest.task!r}; only the tasks {sorted(CUT_TASKS)} are cut'
        )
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
    padding = {
        c.role: (-(-c.shape[1] // LOGITS_WIDTH_STEP) * LOGITS_WIDTH_STEP, LOGITS_PADDING)
        for c in cuts
        if c.layout == 'nc'
    }
    rows = onnx_cut.outputs_to_rows(
        maps_path, cut_path, cuts, sigmoid_roles=SIGMOID_ROLES, row_padding=padding
    )
    prove_identity(cut_path, rows, folder, manifest.spec, size)
    return Prepared(cut_path, input_name, tuple(rows), sha256_file(cut_path), size)


def _compared(
    role: str, forward_map: np.ndarray, buffer: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The NumPy map of ``role`` and the engine buffer in one layout, ``None`` when the buffer's padding is not
    ``LOGITS_PADDING``.

    A classifier's forward holds ``[B, nc]`` and its buffer ``[B, 1, padded]``: the real columns are compared, and
    the padding apart, or its size would hide an error in a real logit from a bar relative to the largest value.
    A head's forward holds ``[B, C, anchors]`` (the prototypes ``[B, C, H, W]``), its buffer ``[B, rows, C]``.
    """
    if role != 'logits':
        # the prototypes are ``[B, nm, H, W]``: their cells are the rows, as the anchors of a flat map are
        return forward_map.reshape(*forward_map.shape[:2], -1).transpose(0, 2, 1), buffer
    classes = forward_map.shape[1]
    if not (buffer[:, 0, classes:] == LOGITS_PADDING).all():
        return None
    return forward_map, buffer[:, 0, :classes]


def _held_to_bars(
    expected: dict[str, np.ndarray], actual: dict[str, np.ndarray]
) -> dict[str, float]:
    """``reference.compare_final_outputs``, the angle maps against :data:`ANGLE_RTOL` and every other map against
    ``reference.RTOL``."""
    angle = {name for name in expected if name.endswith('.angle')}
    errors = reference.compare_final_outputs(
        {n: v for n, v in expected.items() if n not in angle},
        {n: v for n, v in actual.items() if n not in angle},
    )
    if angle:
        errors |= reference.compare_final_outputs(
            {n: expected[n] for n in angle}, {n: actual[n] for n in angle}, rtol=ANGLE_RTOL
        )
    return errors


def prove_identity(
    cut_path: Path, cuts: Sequence[CutTensor], folder: Path, spec: dict[str, Any], size: int
) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights, in the layout the tail reads.

    Each engine output is the flat anchor buffer of one role, ``[B, anchors, C]`` with the levels' rows one after
    another (``y * W + x`` within a level): the box buffer holds the raw box maps, the class buffer the sigmoid of the
    raw class maps, a pose model's key-point buffer the raw key-point maps and an oriented model's angle buffer the
    raw angle maps; a segmentation model's coefficient buffer the raw coefficient maps and its prototype buffer the
    cells of the prototypes. The NumPy forward holds ``[B, C, anchors]`` raw maps in the same level order, so it is
    transposed the same way. A wrong level order or a missing transpose changes the numbers, and this is where it
    is caught. A classifier's buffer is its one row of logits (:func:`_compared`).

    The raw values are held to ``reference.RTOL``, the bar the converter held the same weights to, the angle maps to
    :data:`ANGLE_RTOL`; the class buffer is then held to the sigmoid of the graph's own raw values (``SIGMOID_ATOL``). Both run on the CPU before any TensorRT
    build: this says which weights the graph carries, not how precise an engine is.

    Raises:
        IdentityError: A raw map differs from the NumPy forward by more than its bar, the class buffer is
            not the sigmoid of its raw maps, or a classifier's padding is not ``LOGITS_PADDING``.
    """
    import onnxruntime as ort

    model, raw_of = onnx_cut.with_sigmoid_inputs(cut_path, cuts)
    for cut in cuts:
        if cut.role in SIGMOID_ROLES and cut.tensor not in raw_of:
            raise IdentityError(
                f'{cut_path}: the cut graph is not the weights of {folder}: {cut.tensor} is not a sigmoid'
            )
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    names = [*(c.tensor for c in cuts), *raw_of.values()]
    tensors = load_file(str(folder / common.MODEL_FILE))
    forward = yolo_numpy.YoloNumpy(spec, tensors)
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    for photo, image in yolo.public_images(size).items():
        mine = forward.run(image)
        theirs = dict(zip(names, session.run(names, {input_name: image}), strict=True))
        for cut in cuts:
            name = f'{photo}.{cut.role}'
            pair = _compared(
                cut.role, mine[NUMPY_MAPS[cut.role]], theirs[raw_of.get(cut.tensor, cut.tensor)]
            )
            if pair is None:
                raise IdentityError(
                    f'{cut_path}: the cut graph is not the weights of {folder}: the padding of {name} is not '
                    f'{LOGITS_PADDING}'
                )
            expected[name], actual[name] = pair
            if cut.tensor in raw_of:
                off = np.abs(theirs[cut.tensor] - yolo_numpy.sigmoid(actual[name])).max()
                if not off <= SIGMOID_ATOL:
                    raise IdentityError(
                        f'{cut_path}: the cut graph is not the weights of {folder}: {name} is {off:.3g} from '
                        f'the sigmoid of its raw maps, above {SIGMOID_ATOL:.3g}'
                    )
    try:
        return _held_to_bars(expected, actual)
    except reference.ReferenceMismatchError as exc:
        raise IdentityError(
            f'{cut_path}: the cut graph is not the weights of {folder}: {exc}'
        ) from exc


def calibration_input(photos: Sequence[np.ndarray], prepared: Prepared) -> np.ndarray:
    """The calibration photos letterboxed to the model's size: float32 ``[N, 3, size, size]`` RGB in 0..1, as the
    model sees a photo before the engine's own ``uint8`` prefix."""
    from ultralytics.data.augment import LetterBox

    size = prepared.size
    letterbox = LetterBox((size, size), auto=False)
    out = []
    for photo in photos:
        boxed: Any = letterbox(image=photo)
        rgb = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        out.append(rgb / np.float32(255.0))
    return np.stack(out)
