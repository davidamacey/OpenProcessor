"""Convert an Ultralytics checkpoint (detect, segment, pose, obb or classify) to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.yolo convert yolo26s.pt --out models/yolo26s/1 --name yolo26s --source-url URL
    cd export && python -m weights.yolo verify  models/yolo26s/1 yolo26s.pt

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

The source is a ``.pt`` (read with Ultralytics' restricted loader, never a plain unpickle) or the ONNX an
Ultralytics export wrote (the published plate detector asset; detect only). The families are YOLO26 and YOLO11,
and the older Ultralytics ones, YOLOv8 (``C2f`` blocks) and YOLOv5u (the anchor-free YOLOv5: ``C3`` blocks, a 6 x 6
stem), whose heads keep two 3x3 convolutions per class tower (``legacy`` in ``parse_model``). Their P6 yamls (a fourth
level at stride 64, usually a 1280 px input: ``yolov5s6u.pt``, ``yolov8-p6.yaml``; ``C2`` blocks in the YOLOv8 one) are the families
``yolov5u-p6`` and ``yolov8-p6``. Batch norm is folded, the head the
product serves is kept (the NMS-free one-to-one head of YOLO26, or the one-to-many head with the export recipe's
NMS; the oriented-box head with its angle branch; the segmentation head with its mask-coefficient branch and
prototypes; the pose head with its keypoint branch; the classification head with its softmax), the task is read
from the head class and recorded in ``model.json``, and the written folder is verified: structure against the architecture the source defines, then a NumPy
forward built only from the safetensors against the source framework (PyTorch for a ``.pt``, ONNX Runtime
for an ONNX) per layer and on the final rows, on two public images, at 1e-4 relative (a ``.pt`` is compared in
float64 on both sides, :func:`numeric_checks`). Anything off leaves
``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md`` section 6.6.

Docs read: Ultralytics 8.4.220 ``cfg/models/v8/yolov8.yaml``, ``cfg/models/v8/yolov8-p6.yaml``, ``cfg/models/v5/yolov5.yaml``,
``cfg/models/v5/yolov5-p6.yaml``, ``nn/modules/block.py`` (``C2``), ``nn/tasks.py`` (``parse_model``, ``torch_safe_load``, ``DetectionModel``, ``OBBModel``,
``ClassificationModel``, ``SegmentationModel``, ``PoseModel``), ``nn/modules/head.py`` (``Detect``, ``OBB``, ``OBB26``,
``Classify``, ``Segment``, ``Segment26``, ``Pose``, ``Pose26``), ``nn/modules/block.py`` (``Proto``, ``Proto26``), ``utils/ops.py`` (``process_mask``), ``utils/nms.py``
(``non_max_suppression``, ``TorchNMS.fast_nms``), ``utils/tal.py`` (``dist2rbox``), ``utils/metrics.py``
(``batch_probiou``), ``engine/exporter.py`` (``NMSModel``); ONNX Runtime 1.30 Python API (``SessionOptions``, ``InferenceSession``).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import itertools
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from safetensors import safe_open

from src.domain.model_families import (
    MAX_DET,
    NMS_CONF,
    NMS_IOU,
    PROBE_ARCHITECTURES,
    is_original_yolov5,
    probe_decoder,
)
from src.utils.http_download import sha256_file
from weights import (
    common,
    public_images as public_images_module,
    reference,
    yolo_numpy,
    yolo_onnx,
    yolov5_pt,
)
from weights.yolo_numpy import YoloNumpy, expected_shapes


_SCALES = 'nsmlx'
# the registry's fused-head probe architectures, newest first: the families the converter verified
_FAMILIES = (
    *(a for a in reversed(PROBE_ARCHITECTURES) if probe_decoder(a) == 'fused'),
    'yolov8',
    'yolov5u',
    'yolov8-p6',
    'yolov5u-p6',
)
_TOOLS = ('ultralytics', 'torch', 'numpy', 'onnx', 'onnxruntime', 'safetensors')
_ROW_FLOOR = 0.05  # share of the best score under which a final row is not compared
_ROW_GAP = 1e-3  # a row must lead the next by this share of its score to be compared
# A row scoring under this is no detection: Ultralytics' `non_max_suppression` and `predict` drop it (default
# `conf` 0.25, the constant of the registry's NMS recipe), so a photo whose best row is below it is an image the
# model finds nothing on. The rows of an end-to-end head below it are the top-k filler, whose scores (1e-4 to 1e-3 of
# a one-class plate model on a photo of faces) carry float noise that is large next to them.
_FOUND_FLOOR = NMS_CONF


@dataclass(frozen=True)
class Loaded:
    """One source, read: what to write and what to hold the written file to."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    class_names: list[str]
    source: common.SourceEntry
    imgsz: int
    scale: str
    family: str
    task: str
    model: Any = None  # the live torch model (a .pt source)
    torch_reference: Callable[[np.ndarray], dict[str, np.ndarray]] | None = (
        None  # when the model's own forward is not Ultralytics'
    )
    onnx_path: Path | None = None  # the ONNX (an ONNX source)


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


# ------------------------------------------------------------------------------------------ sources


def load_yolov5(path: Path, url: str) -> Loaded:
    """An original YOLOv5 ``.pt`` (``weights.yolov5_pt``: restricted unpickle, no code of the checkpoint's repository)."""
    model, opt = yolov5_pt.load_checkpoint(path)
    imgsz = yolov5_pt.image_size(opt, int(model.model[-1].nl))
    spec, tensors = yolov5_pt.describe(model, imgsz)
    return Loaded(
        spec=spec,
        tensors=tensors,
        class_names=yolov5_pt.class_names(model),
        source=common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path)),
        imgsz=imgsz,
        scale=spec['scale'],
        family=spec['family'],
        task='detect',
        model=model,
        torch_reference=lambda x: yolov5_pt.reference(model, x),
    )


def load_pt(path: Path, url: str) -> Loaded:
    """A ``.pt`` through the restricted loader; a QAT checkpoint or an unsupported module is refused."""
    if is_original_yolov5(path):
        return load_yolov5(path, url)
    from ultralytics.nn.tasks import _SafeLoad, torch_safe_load

    from weights import yolo_spec

    if not _SafeLoad.SUPPORTED:
        raise common.ConversionError(
            'this torch cannot do a restricted load; a plain unpickle is refused'
        )
    ckpt, _ = torch_safe_load(str(path), safe_only=True)
    if ckpt.get('modelopt'):
        raise common.ConversionError(f'{path}: a quantization-aware checkpoint is not converted')
    model = (ckpt.get('ema') or ckpt.get('model')).float().train(False)
    train_args = ckpt.get('train_args') or {}
    imgsz = int(train_args.get('imgsz', 640))
    # An older checkpoint records no yaml file name on the model (YOLOv8's) or the path of the trainer's own
    # (YOLOv5u's), and no task: the run's `model` argument names the yaml, the head class the task.
    if not Path(str(model.yaml.get('yaml_file', ''))).name.endswith(('.yaml', '.yml')):
        model.yaml['yaml_file'] = str(train_args.get('model', ''))
    if getattr(model, 'task', None) is None:
        model.task = yolo_spec.read_task(model).task
    spec, tensors = yolo_spec.describe_model(model, imgsz)
    return Loaded(
        spec=spec,
        tensors=tensors,
        class_names=yolo_spec.class_names(model),
        source=common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path)),
        imgsz=imgsz,
        scale=spec['scale'],
        family=spec['family'],
        task=yolo_spec.read_task(model).task,
        model=model,
    )


def _yaml_stem(family: str, scale: str) -> str:
    # Ultralytics names the anchor-free YOLOv5 yaml `yolov5su.yaml` (scale before the `u`) and a P6 yaml
    # `yolov8s-p6.yaml`, `yolov5s-p6.yaml`.
    if family.endswith('-p6'):
        return f'{family.removesuffix("-p6").removesuffix("u")}{scale}-p6'
    if family == 'yolov5u':
        return f'{family[:-1]}{scale}u'
    return f'{family}{scale}'


@functools.cache
def _layer_count(family: str) -> int:
    """The layers a family's yaml lists: every scale of a family has as many, and reading the yaml builds nothing."""
    from ultralytics.nn.tasks import yaml_model_load

    cfg = yaml_model_load(f'{_yaml_stem(family, _SCALES[0])}.yaml')
    return len(cfg['backbone']) + len(cfg['head'])


def _weight_layer_count(names: Iterable[str]) -> int:
    return 1 + max(int(n.split('.')[1]) for n in names if n.startswith('model.'))


def _skeleton(family: str, scale: str, nc: int, tower_nc: int) -> Any:
    """The architecture of ``family``/``scale``: built for ``tower_nc`` classes (the class tower's width
    follows ``min(nc, 100)``), then the last class convolutions are re-made for ``nc``, as a model that was
    fine-tuned from the 80-class weights (``cls_remap``) has them."""
    from torch import nn
    from ultralytics.nn.tasks import DetectionModel

    stem = _yaml_stem(family, scale)
    model: Any = DetectionModel(f'{stem}.yaml', ch=3, nc=tower_nc, verbose=False).train(False)
    head = model.model[-1]
    if nc != tower_nc:
        for name in ('cv3', 'one2one_cv3'):
            for tower in getattr(head, name, None) or ():
                last = tower[-1]
                tower[-1] = nn.Conv2d(last.in_channels, nc, 1)
        head.nc, head.no = nc, nc + head.reg_max * 4
    return model


def load_onnx(path: Path, url: str) -> Loaded:
    """An Ultralytics ONNX export: the architecture is the one whose tensors match the file exactly."""
    from weights import yolo_spec

    proto = yolo_onnx.load_onnx(path)
    meta = yolo_onnx.metadata(proto)
    yolo_onnx.require_task(meta, 'detect')
    names = yolo_onnx.class_names(meta)
    imgsz = yolo_onnx.image_size(meta)
    weights = yolo_onnx.weight_tensors(proto)
    shapes = {n: tuple(a.shape) for n, a in weights.items()}
    hint = yolo_onnx.family_hint(meta)
    candidates = [hint] if hint else []
    candidates += [(f, s) for f in _FAMILIES for s in _SCALES if (f, s) != hint]
    layers = _weight_layer_count(weights)
    # A wrong family is told by its layer count, before a model is built for it: a build costs about half a second.
    candidates = [(f, s) for f, s in candidates if _layer_count(f) == layers]
    for (family, scale), tower_nc in itertools.product(candidates, dict.fromkeys((len(names), 80))):
        model = _skeleton(family, scale, len(names), tower_nc)
        spec, _ = yolo_spec.describe_model(model, imgsz, with_tensors=False)
        if expected_shapes(spec) == shapes:
            spec['scale'] = scale
            return Loaded(
                spec=spec,
                tensors=weights,
                class_names=names,
                source=common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path)),
                imgsz=imgsz,
                scale=scale,
                family=family,
                task='detect',
                onnx_path=path,
            )
    raise common.ConversionError(
        f'{path}: no supported architecture ({", ".join(_FAMILIES)} at n..x) has exactly these tensors'
    )


def load_source(path: Path, url: str) -> Loaded:
    if path.suffix == '.pt':
        return load_pt(path, url)
    if path.suffix == '.onnx':
        return load_onnx(path, url)
    raise common.ConversionError(f'{path}: expected a .pt or an .onnx file')


# ----------------------------------------------------------------------------------- the manifest


def model_spec(src: Loaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the architecture the source defines (never from the file)."""
    shapes = expected_shapes(src.spec)
    head = src.spec['layers'][-1]
    if head['type'] == 'Classify':
        cls_last = f'model.{head["index"]}.linear.weight'
    elif head['type'] == yolov5_pt.HEAD:
        cls_last = f'model.{head["index"]}.m.0.weight'  # `na * (5 + nc)` outputs
    else:
        cls_last = f'model.{head["index"]}.{head["attrs"]["cls_branch"]}.0.2.weight'
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=src.family,
        scale=src.scale,
        task=src.task,
        input_shape=(src.spec['input']['channels'], src.imgsz, src.imgsz),
        class_names=tuple(src.class_names),
        num_classes=head['attrs']['nc'] if head['type'] == yolov5_pt.HEAD else shapes[cls_last][0],
        tensor_shapes=shapes,
        spec=src.spec,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='yolo', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- reference


def public_images(size: int, check_dir: Path | None = None) -> dict[str, np.ndarray]:
    """The two public COCO photos (or the caller's ``check_dir``), letterboxed to ``size``: float32
    ``[1, 3, S, S]`` RGB."""
    from ultralytics.data.augment import LetterBox

    out = {}
    photos = (
        public_images_module.load_dir_bgr(check_dir)
        if check_dir
        else public_images_module.load_bgr()
    )
    for key, bgr in photos.items():
        boxed: Any = LetterBox((size, size), auto=False)(image=bgr)
        rgb = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        out[key] = rgb[None]
    return out


def _torch_reference(model: Any, spec: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-layer outputs, the raw head and the served answer of the source model on ``x``."""
    import torch

    head = model.model[-1]
    layers = len(model.model) - 1
    captured: dict[str, np.ndarray] = {}
    handles = [
        model.model[i].register_forward_hook(
            lambda _m, _i, out, key=f'model.{i}': captured.__setitem__(key, out.detach().numpy())
        )
        for i in range(layers)
    ]
    task = spec['layers'][-1]['type']
    end2end = bool(spec['layers'][-1]['attrs'].get('end2end'))
    if end2end:
        head.end2end = True
    tensor = torch.from_numpy(x)
    try:
        with torch.no_grad():
            _, preds = model(tensor)
            if task == 'Classify':
                captured['head.logits'] = preds.numpy()
            else:
                raw = preds['one2one'] if 'one2one' in preds and end2end else preds
                captured['head.boxes'], captured['head.scores'] = (
                    raw['boxes'].numpy(),
                    raw['scores'].numpy(),
                )
                _task_raw(captured, task, raw)
            captured['output'] = _served(model, head, tensor, (task, end2end))
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _task_raw(captured: dict[str, np.ndarray], head_type: str, raw: dict[str, Any]) -> None:
    """The raw outputs a task's branch adds to the box and class predictions."""
    if head_type in ('OBB', 'OBB26'):
        captured['head.angle'] = raw['angle'].numpy()
    elif head_type in ('Segment', 'Segment26'):
        captured['head.coeffs'] = raw['mask_coefficient'].numpy()
        captured['head.protos'] = raw['proto'].numpy()
    elif head_type in ('Pose', 'Pose26'):
        captured['head.kpts'] = raw['kpts'].numpy()


def _rows_of(served: Any) -> np.ndarray:
    """The rows of an export-mode answer: a segmentation model returns ``(rows, prototypes)``."""
    return np.asarray((served[0] if isinstance(served, tuple) else served).numpy())


def _served(model: Any, head: Any, x: Any, kind: tuple[str, bool]) -> np.ndarray:
    """The served answer by task: classification probabilities, oriented rows, or detection rows (which
    segmentation and pose carry their coefficients and keypoints in)."""
    import torch

    task, end2end = kind
    if task == 'Classify':
        with torch.no_grad():
            return np.asarray(model(x)[0].numpy())
    if task in ('OBB', 'OBB26'):
        return _served_obb(model, head, x, end2end)
    return _served_rows(model, head, x, end2end)


def _served_obb(model: Any, head: Any, x: Any, end2end: bool) -> np.ndarray:
    """``[B, max_det, 7]`` oriented rows: ``Detect.postprocess`` (one-to-one head) or ``non_max_suppression(rotated=True)``."""
    import torch
    from ultralytics.utils.nms import non_max_suppression

    saved = {key: getattr(head, key) for key in ('export', 'format', 'max_det')}
    head.export, head.format, head.max_det = True, 'onnx', MAX_DET
    try:
        with torch.no_grad():
            if end2end:
                return np.asarray(model(x).numpy())
            decoded = model(x)
    finally:
        for key, value in saved.items():
            setattr(head, key, value)
    kept = non_max_suppression(
        decoded, NMS_CONF, NMS_IOU, agnostic=False, max_det=MAX_DET, nc=head.nc, rotated=True
    )
    out = np.asarray(x.new_zeros((x.shape[0], MAX_DET, 7)).numpy())
    for i, rows in enumerate(kept):
        out[i, : len(rows)] = rows.numpy()
    return out


def _served_rows(model: Any, head: Any, x: Any, end2end: bool) -> np.ndarray:
    """What the export serves: ``Detect.postprocess`` rows, or Ultralytics' ``NMSModel`` over the decode."""
    import torch
    from ultralytics.engine.exporter import NMSModel

    patch = {
        'export': True,
        'format': 'onnx',
        'shape': None,
        'xyxy': not end2end,
        'max_det': MAX_DET,
        'agnostic_nms': not end2end,
    }
    saved = {key: getattr(head, key) for key in patch}
    for key, value in patch.items():
        setattr(head, key, value)
    try:
        with torch.no_grad():
            if end2end:
                return _rows_of(model(x))
            args = SimpleNamespace(
                conf=NMS_CONF, iou=NMS_IOU, max_det=MAX_DET, agnostic_nms=True, dynamic=False,
                batch=x.shape[0], format='onnx', opset=None, quantize=None,
            )  # fmt: skip
            return _rows_of(NMSModel(model, args)(x))
    finally:
        for key, value in saved.items():
            setattr(head, key, value)


def _ort_reference(path: Path, spec: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-layer cut points, the pre-selection head tensor and ``output0`` of the ONNX under the rung-3 session
    policy (one thread). Intermediate tensors are read by adding them to a copy of the graph's outputs (ONNX
    Runtime 1.30, ``InferenceSession.run``: any named graph value can be an output)."""
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(path), load_external_data=False)  # refused earlier: `yolo_onnx.load_onnx`
    cuts = yolo_onnx.cut_points(proto, len(spec['layers']) - 1)
    head = yolo_onnx.head_tensor(proto, len(spec['layers']) - 1)
    if head is None and not yolo_onnx.selects_rows(
        proto
    ):  # nothing follows the head: output0 is the raw head
        head = 'output0'
    known = {o.name for o in proto.graph.output}
    for tensor in [*cuts.values(), *([head] if head else [])]:
        if tensor not in known:
            proto.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        proto.SerializeToString(), opts, providers=['CPUExecutionProvider']
    )
    names = [o.name for o in session.get_outputs()]
    values = dict(zip(names, session.run(names, {session.get_inputs()[0].name: x}), strict=True))
    got = {key: values[tensor] for key, tensor in cuts.items()}
    if head:  # the raw head, so a detector that finds nothing on the check photos is still compared
        got['head.decoded'] = values[head]
    if head != 'output0':  # a non-end2end export has no served rows: its output is the raw head
        got['output'] = values['output0']
    return got


def _file_tensors(folder: Path) -> dict[str, np.ndarray]:
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        return {k: f.get_tensor(k) for k in list(f.keys())}


def _solid_rows(rows: np.ndarray) -> int:
    """How many leading rows of ``[1, K, 6]`` can be compared one by one.

    Near-equal scores swap places between two correct forwards (the tail of a top-k list is noise), so a row
    counts only while it scores at least ``_ROW_FLOOR`` of the best and leads the next row by more than
    ``_ROW_GAP`` of itself. An image the source finds nothing on (a pose or segmentation model on a photo with
    no person, a plate model on a photo of faces: its best row scores under ``_FOUND_FLOOR``) has no rows: 0, and
    the other side must find nothing either (``_output_errors``). Rows that are all tied also give 0 but are not
    an empty image (``_nothing_found``): there is no order to compare, and the raw head outputs carry the check.
    """
    scores = rows[0, :, 4]
    if scores[0] < _FOUND_FLOOR:
        return 0
    n = 0
    for i, score in enumerate(scores):
        gap = score - scores[i + 1] if i + 1 < len(scores) else score
        if score < _ROW_FLOOR * scores[0] or gap <= _ROW_GAP * score:
            break
        n += 1
    return n


def _nothing_found(rows: np.ndarray) -> bool:
    return bool(rows[0, 0, 4] < _FOUND_FLOOR)


def _extra_groups(head: dict[str, Any], width: int) -> list[tuple[str, np.ndarray]]:
    """The columns after ``[box, score, class]`` of a served row, by what they hold: the angle of an oriented box,
    the mask coefficients of a segmentation, or the keypoints of a pose (position and visibility apart, so the
    pixel scale of one does not hide an error of the other)."""
    cols = np.arange(6, width)
    kind = head['type']
    if kind in ('OBB', 'OBB26'):
        return [('angle', cols)]
    if kind in ('Segment', 'Segment26'):
        return [('coeffs', cols)]
    if kind in ('Pose', 'Pose26'):
        dims = head['attrs']['kpt_shape'][1]
        if dims == 3:
            visible = (cols - 6) % 3 == 2
            return [('kpts', cols[~visible]), ('kpts_visible', cols[visible])]
        return [('kpts', cols)]
    return []


def _output_errors(
    image: str, ref: np.ndarray, mine: np.ndarray, head: dict[str, Any]
) -> dict[str, float]:
    """Errors of the served answer on one image: the probabilities of a classifier, or the leading rows of a
    detector split by column group (an oriented box adds its angle, a segmentation its coefficients, a pose
    its keypoints)."""
    if ref.ndim == 2:  # classification probabilities [B, nc]
        return {f'{image}.probs': reference.relative_error(ref, mine)}
    n = _solid_rows(ref)
    groups: list[tuple[str, Any]] = [
        ('boxes', slice(0, 4)),
        ('scores', slice(4, 5)),
        ('classes', slice(5, 6)),
        *_extra_groups(head, ref.shape[2]),
    ]
    if n == 0 and not _nothing_found(ref):  # tied rows: nothing to compare one by one
        return {}
    if n == 0:  # nothing found on this image: the file's forward must find nothing either
        found = mine[mine[..., 4] >= _FOUND_FLOOR]
        return {
            f'{image}.{part}': float(np.abs(found[..., cols]).max()) if found.size else 0.0
            for part, cols in groups
        }
    return {
        f'{image}.{part}': reference.relative_error(ref[:, :n, cols], mine[:, :n, cols])
        for part, cols in groups
    }


def _mask_errors(
    image: str, ref: dict[str, np.ndarray], mine: dict[str, np.ndarray], size: tuple[int, int]
) -> dict[str, float]:
    """The share of mask pixels on which the file's NumPy assembly (``yolo_numpy.process_masks``) and
    Ultralytics' ``process_mask(..., upsample=True)`` disagree, over the well-separated leading rows.
    Each side assembles from its own rows and prototypes, so a wrong coefficient or prototype shows too."""
    import torch
    from ultralytics.utils.ops import process_mask

    n = _solid_rows(ref['output'])
    if n == 0 and not _nothing_found(ref['output']):
        return {}
    if n == 0:
        return {f'{image}.masks': float((mine['output'][0, :, 4] >= _FOUND_FLOOR).any())}
    # `process_mask` casts the prototypes to float32 itself, so both sides assemble in float32.
    theirs, ours = (side['output'][0, :n].astype(np.float32) for side in (ref, mine))
    want = process_mask(
        torch.from_numpy(ref['head.protos'][0]).float(),
        torch.from_numpy(theirs[:, 6:]),
        torch.from_numpy(theirs[:, :4]),
        size,
        upsample=True,
    ).numpy()
    protos = mine['head.protos'][0].astype(np.float32)
    got = yolo_numpy.process_masks(protos, ours[:, 6:], ours[:, :4], size)
    return {f'{image}.masks': float((got != want).mean())}


def _raw_errors(
    image: str, ref: dict[str, np.ndarray], mine: dict[str, np.ndarray]
) -> dict[str, float]:
    """Errors of the raw head outputs (``head.*``, before any selection of rows) on one image.

    They need no detection, so a model whose classes are absent from the check photos is verified all the same.
    An ONNX source gives ``head.decoded``, the graph's own pre-selection tensor (``yolo_onnx.head_tensor``); a graph
    that does not expose it gives none: ``{}``, and the final rows alone must then carry the check
    (``numeric_checks``)."""
    keys = sorted(k for k in ref if k.startswith('head.'))
    return {f'{image}.raw.{k[5:]}': reference.relative_error(ref[k], mine[k]) for k in keys}


def _in_layout_of(ref: np.ndarray, mine: np.ndarray) -> np.ndarray:
    """``mine`` (boxes as corners) with its boxes in the layout the export serves: corners, or centre and size
    (``xywh``, a non-end2end Ultralytics export). The two differ by a fixed map, so a wrong weight matches
    neither; the layout whose boxes are nearer ``ref`` is taken."""
    centre = mine.copy()
    centre[:, :2] = (mine[:, :2] + mine[:, 2:4]) / 2
    centre[:, 2:4] = mine[:, 2:4] - mine[:, :2]
    err = [float(np.abs(ref[:, :4] - m[:, :4]).max()) for m in (mine, centre)]
    return mine if err[0] <= err[1] else centre


@contextlib.contextmanager
def _in_float64(model: Any) -> Iterator[None]:
    """The torch ``model`` in float64 inside the block and in its own type again after it (callers use it later).
    ``None`` (no torch source): nothing."""
    if model is None:
        yield
        return
    dtype = next(model.parameters()).dtype
    model.double()
    try:
        yield
    finally:
        model.to(dtype)


def numeric_checks(
    folder: Path, src: Loaded, images: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(module errors, final-output errors)`` of the file's NumPy forward against the source framework.

    Module errors are the worst over the images; final outputs are per image and per column group (boxes,
    scores, classes, and the angle of an oriented box), so a score error is not hidden by the pixel scale of
    the boxes.

    A torch source is compared in float64 on both sides: the limit is there to tell whether the file holds the
    model, and the float32 rounding of the two forwards alone passes it on a large oriented-box model. An ONNX
    source is a float32 graph that ONNX Runtime runs as such; ours stays float32 beside it, as float64 on our
    side alone came no closer on real exports (worst near 4e-6 either way).
    """
    dtype = np.float32 if src.model is None else np.float64
    net = YoloNumpy(src.spec, {k: v.astype(dtype) for k, v in _file_tensors(folder).items()})
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    compared_rows = 0
    with _in_float64(src.model):
        for image, photo in images.items():
            x = photo.astype(dtype)
            mine = net.run(x)
            ref = (
                src.torch_reference(x)
                if src.torch_reference is not None
                else _torch_reference(src.model, src.spec, x)
                if src.model is not None
                else _ort_reference(cast('Path', src.onnx_path), src.spec, x)
            )
            if 'head.decoded' in ref:
                mine = {
                    **mine,
                    'head.decoded': _in_layout_of(ref['head.decoded'], mine['head.decoded']),
                }
            cuts = {k: v for k, v in ref.items() if k != 'output'}
            errs = reference.compare_modules(cuts, {k: mine[k] for k in cuts}, rtol=float('inf'))
            for key, err in errs.items():
                modules[key] = max(modules.get(key, 0.0), err)
            head = src.spec['layers'][-1]
            raw = _raw_errors(image, ref, mine)
            outputs.update(raw)
            rows = ref.get(
                'output'
            )  # a non-end2end ONNX export serves the raw head: nothing more to select
            if (
                rows is not None and not raw and rows.ndim == 3
            ):  # no raw head to lean on: rows must compare
                n = _solid_rows(rows)
                if n == 0 and not _nothing_found(rows):
                    raise common.ConversionError(
                        'the final rows have no well-separated leading rows to compare'
                    )
                compared_rows += n
            if rows is not None:
                outputs.update(_output_errors(image, rows, mine['output'], head))
            if head['type'] in ('Segment', 'Segment26'):
                outputs.update(_mask_errors(image, ref, mine, x.shape[2:]))
    no_raw = not any('.raw.' in k for k in outputs)
    if images and compared_rows == 0 and no_raw and src.spec['layers'][-1]['type'] != 'Classify':
        raise common.ConversionError(
            'the final rows have no well-separated leading rows to compare on any image, '
            'and the ONNX graph exposes no raw head tensor: convert the .pt checkpoint, or pass '
            "--check-images DIR with photos that contain the model's classes"
        )
    return modules, outputs


def verify(
    folder: Path,
    src: Loaded,
    name: str,
    version: int,
    images: dict[str, np.ndarray],
    rtol: float = 1e-4,
) -> common.ModelManifest:
    """Structure, then numbers; ``common.verify_model`` records the verdict and raises on any failure."""
    spec = model_spec(src, name, version)
    problems = common.structure_problems(folder, spec)
    if problems:  # no point running a forward on a file that is not the architecture
        return common.verify_model(folder, spec, module_errors={}, output_errors={}, rtol=rtol)
    modules, outputs = numeric_checks(folder, src, images)
    return common.verify_model(
        folder, spec, module_errors=modules, output_errors=outputs, rtol=rtol
    )


# --------------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument('source', type=Path, help='.pt checkpoint or Ultralytics .onnx export')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--source-url', required=True, help='where the upstream file is published')
    conv.add_argument('--version', type=int, default=1)
    conv.add_argument(
        '--check-images',
        type=Path,
        help="a folder of photos that show the model's classes, checked instead of the public photos",
    )
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    ver.add_argument('--source-url', default='unknown:verify', help='recorded only on convert')
    for p in (conv, ver):
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = load_source(args.source, args.source_url)
        images = public_images(src.imgsz, getattr(args, 'check_images', None))
        if args.command == 'convert':
            manifest = convert(src, args.out, args.name, args.version)
            folder, name, version = args.out, manifest.name, manifest.version
        else:
            folder = args.folder
            old = common.load_manifest(folder)
            name, version = old.name, old.version
        done = verify(folder, src, name, version, images, args.rtol)
    except (
        common.ConversionError,
        common.VerificationError,
        reference.ReferenceMismatchError,
    ) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        return 1
    worst = max([*done.verification.modules.values(), *done.verification.outputs.values()])
    print(f'{done.name}: verified, worst relative error {worst:.3g} ({len(done.tensors)} tensors)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
