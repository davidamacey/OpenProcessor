"""The graph of a live Ultralytics detection model as ``model.json`` ``spec`` data, plus its folded tensors.

The pickled module attributes define the graph, not the YAML the model was built from (a trained model's
``yaml`` can disagree with its modules after edits), so every module is read from the live object: its class,
the attributes the forward pass uses, its children. A module class that is not on the list below raises
``ConversionError`` naming the module path; there is no fallback. Batch norm is folded into the preceding
convolution here (``common.fold_batch_norm``, float64 arithmetic), so the written tensors are what the engine
runs and the numeric check against the unfolded source model proves the fold too.

Five tasks are converted: ``detect``, ``obb`` (the ``OBB`` head of YOLO11 and the ``OBB26`` head of YOLO26),
``classify`` (the ``Classify`` head), ``segment`` (``Segment`` with its ``Proto``; ``Segment26`` with ``Proto26``) and
``pose`` (``Pose``; ``Pose26``, whose keypoint convolution is a separate ``cv4_kpts`` and whose keypoints are
decoded without the factor two).

Sources: Ultralytics 8.4.220 ``nn/modules/{conv,block,head}.py`` (``Detect``, ``OBB``, ``OBB26``, ``Classify``,
``Segment``, ``Segment26``, ``Pose``, ``Pose26``, ``Proto``, ``Proto26``)
and ``nn/tasks.py`` (``DetectionModel``, ``OBBModel``, ``ClassificationModel``, ``SegmentationModel``,
``PoseModel``, ``parse_model``);
``src/domain/model_families.py`` for the head kind and the served post-processing recipe.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from ultralytics.nn.modules.block import (
    C2,
    C2PSA,
    C3,
    SPPF,
    Attention,
    Bottleneck,
    C2f,
    C3k,
    C3k2,
    Proto,
    Proto26,
    PSABlock,
)
from ultralytics.nn.modules.conv import Concat, Conv, DWConv
from ultralytics.nn.modules.head import (
    OBB,
    OBB26,
    Classify,
    Detect,
    Pose,
    Pose26,
    Segment,
    Segment26,
)
from ultralytics.nn.tasks import (
    ClassificationModel,
    DetectionModel,
    OBBModel,
    PoseModel,
    SegmentationModel,
)

from src.domain.model_families import MAX_DET, NMS_CONF, NMS_IOU, ONE2ONE, head_kind_of
from weights.common import ConversionError, fold_batch_norm


Tensors = dict[str, np.ndarray]
Desc = dict[str, Any]
# `(yolov5s6u).yaml` and `yolov8s-p6.yaml` are the P6 forms: a fourth level at stride 64 (group `p6`)
_FAMILY = re.compile(
    r'^(yolo(?:v)?\d+)[a-z]*(?P<p6>-p6|6)?(?:u)?(?:-(?:cls|obb|seg|pose))?\.ya?ml$'
)


def _pair(value: Any) -> list[int]:
    return [int(v) for v in value] if isinstance(value, (tuple, list)) else [int(value), int(value)]


def _conv_attrs(c: nn.Conv2d, path: str) -> dict[str, Any]:
    if _pair(c.dilation) != [1, 1] or c.padding_mode != 'zeros':
        raise ConversionError(f'{path}: dilation or non-zero padding mode is not supported')
    return {
        'c1': int(c.in_channels),
        'c2': int(c.out_channels),
        'k': _pair(c.kernel_size),
        's': _pair(c.stride),
        'p': _pair(c.padding),
        'g': int(c.groups),
    }


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32)


def _conv_block(m: Conv, path: str, tensors: Tensors | None) -> tuple[str, dict[str, Any], dict]:
    act = (
        'silu'
        if isinstance(m.act, nn.SiLU)
        else 'identity'
        if isinstance(m.act, nn.Identity)
        else None
    )
    if act is None:
        raise ConversionError(f'{path}: activation {type(m.act).__name__} is not supported')
    attrs = {**_conv_attrs(m.conv, path), 'act': act}
    if tensors is not None:
        weight, bias = _f32(m.conv.weight), None if m.conv.bias is None else _f32(m.conv.bias)
        bn = getattr(m, 'bn', None)
        if bn is None:
            if bias is None:
                raise ConversionError(f'{path}: a convolution with neither batch norm nor bias')
            folded = (weight, bias)
        elif (
            isinstance(bn, nn.BatchNorm2d)
            and bn.running_mean is not None
            and bn.running_var is not None
        ):
            folded = fold_batch_norm(
                weight,
                bias,
                _f32(bn.weight),
                _f32(bn.bias),
                _f32(bn.running_mean),
                _f32(bn.running_var),
                bn.eps,
            )
        else:
            raise ConversionError(
                f'{path}: batch norm of type {type(bn).__name__} is not supported'
            )
        tensors[f'{path}.conv.weight'], tensors[f'{path}.conv.bias'] = folded
    return type(m).__name__, attrs, {}


def _plain_conv(
    m: nn.Conv2d, path: str, tensors: Tensors | None
) -> tuple[str, dict[str, Any], dict]:
    if m.bias is None:
        raise ConversionError(f'{path}: a plain convolution without bias')
    if tensors is not None:
        tensors[f'{path}.weight'], tensors[f'{path}.bias'] = _f32(m.weight), _f32(m.bias)
    return 'Conv2d', _conv_attrs(m, path), {}


def _conv_transpose(
    m: nn.ConvTranspose2d, path: str, tensors: Tensors | None
) -> tuple[str, dict[str, Any], dict]:
    """The prototype head's 2x upsample: ``ConvTranspose2d(c, c, 2, 2, 0)``, no activation, with bias."""
    if (
        _pair(m.kernel_size) != [2, 2]
        or _pair(m.stride) != [2, 2]
        or _pair(m.padding) != [0, 0]
        or _pair(m.output_padding) != [0, 0]
        or _pair(m.dilation) != [1, 1]
        or m.groups != 1
        or m.bias is None
    ):
        raise ConversionError(
            f'{path}: only ConvTranspose2d(k=2, s=2, p=0, groups=1, bias) is supported'
        )
    if tensors is not None:
        tensors[f'{path}.weight'], tensors[f'{path}.bias'] = _f32(m.weight), _f32(m.bias)
    return 'ConvTranspose2d', {'c1': int(m.in_channels), 'c2': int(m.out_channels), 'k': [2, 2]}, {}


def _linear(m: nn.Linear, path: str, tensors: Tensors | None) -> tuple[str, dict[str, Any], dict]:
    if m.bias is None:
        raise ConversionError(f'{path}: a linear layer without bias')
    if tensors is not None:
        tensors[f'{path}.weight'], tensors[f'{path}.bias'] = _f32(m.weight), _f32(m.bias)
    return 'Linear', {'in_features': int(m.in_features), 'out_features': int(m.out_features)}, {}


def _container(
    m: nn.Module, path: str, tensors: Tensors | None
) -> tuple[str, dict[str, Any], dict]:
    return type(m).__name__, {}, dict(m.named_children())


def _with(attrs: Callable[[Any], dict[str, Any]], *names: str) -> Callable[..., Any]:
    def read(m: nn.Module, path: str, tensors: Tensors | None) -> tuple[str, dict[str, Any], dict]:
        return type(m).__name__, attrs(m), {n: getattr(m, n) for n in names}

    return read


def _upsample(
    m: nn.Upsample, path: str, tensors: Tensors | None
) -> tuple[str, dict[str, Any], dict]:
    if m.mode != 'nearest' or m.scale_factor not in (2, 2.0) or m.size is not None:
        raise ConversionError(f'{path}: only x2 nearest upsampling is supported')
    return 'Upsample', {'scale_factor': 2, 'mode': 'nearest'}, {}


# Exact classes only: a subclass (RepConv, Conv2, Segment ...) is a different graph and is refused.
_READERS: dict[type, Callable[..., Any]] = {
    Conv: _conv_block,
    DWConv: _conv_block,
    nn.Conv2d: _plain_conv,
    nn.Linear: _linear,
    nn.ConvTranspose2d: _conv_transpose,
    # The semantic-segmentation branch of `Proto26` (`semseg`) is training only (`Proto26.fuse` drops it): not read.
    Proto: _with(lambda _m: {}, 'cv1', 'upsample', 'cv2', 'cv3'),
    Proto26: _with(
        lambda m: {'refine': len(m.feat_refine)},
        'feat_refine',
        'feat_fuse',
        'cv1',
        'upsample',
        'cv2',
        'cv3',
    ),
    nn.Sequential: _container,
    nn.ModuleList: _container,
    Bottleneck: _with(lambda m: {'add': bool(m.add)}, 'cv1', 'cv2'),
    C3k: _with(lambda _m: {}, 'cv1', 'cv2', 'cv3', 'm'),
    C3: _with(lambda _m: {}, 'cv1', 'cv2', 'cv3', 'm'),
    C2: _with(lambda m: {'c': int(m.c), 'n': len(m.m)}, 'cv1', 'cv2', 'm'),
    C2f: _with(lambda m: {'c': int(m.c), 'n': len(m.m)}, 'cv1', 'cv2', 'm'),
    C3k2: _with(lambda m: {'c': int(m.c), 'n': len(m.m)}, 'cv1', 'cv2', 'm'),
    SPPF: _with(
        lambda m: {
            'k': int(m.m.kernel_size if isinstance(m.m.kernel_size, int) else m.m.kernel_size[0]),
            'n': int(getattr(m, 'n', 3)),
            'add': bool(getattr(m, 'add', False)),
        },
        'cv1',
        'cv2',
    ),
    C2PSA: _with(lambda m: {'c': int(m.c), 'n': len(m.m)}, 'cv1', 'cv2', 'm'),
    PSABlock: _with(lambda m: {'add': bool(m.add)}, 'attn', 'ffn'),
    Attention: _with(
        lambda m: {
            'num_heads': int(m.num_heads),
            'key_dim': int(m.key_dim),
            'head_dim': int(m.head_dim),
            'scale': float(m.scale),
        },
        'qkv',
        'proj',
        'pe',
    ),
    nn.Upsample: _upsample,
    Concat: _with(lambda m: {'d': int(m.d)}),
}


def describe_module(m: nn.Module, path: str, tensors: Tensors | None) -> Desc:
    """The descriptor of ``m`` (and, when ``tensors`` is given, its folded tensors written into it)."""
    reader = _READERS.get(type(m))
    if reader is None:
        raise ConversionError(
            f'{path}: module class {type(m).__module__}.{type(m).__name__} is not supported'
        )
    kind, attrs, kids = reader(m, path, tensors)
    children = {n: describe_module(c, f'{path}.{n}', tensors) for n, c in kids.items()}
    desc: Desc = {'type': kind, 'attrs': attrs}
    if children:
        desc['children'] = children
    return desc


def _dfl_check(head: Any, path: str) -> None:
    if head.reg_max > 1:
        dfl_module: Any = head.dfl
        dfl = dfl_module.conv.weight.detach().cpu().reshape(-1)
        if not torch.equal(dfl, torch.arange(head.reg_max, dtype=dfl.dtype)):
            raise ConversionError(f'{path}.dfl: the integral weights are not 0..reg_max-1')
    elif not isinstance(head.dfl, nn.Identity):
        raise ConversionError(f'{path}.dfl: reg_max 1 needs an identity DFL')


_HEADS: dict[type, str] = {
    Detect: 'detect',
    OBB: 'obb',
    OBB26: 'obb',
    Segment: 'segment',
    Segment26: 'segment',
    Pose: 'pose',
    Pose26: 'pose',
}


def _head(head: Any, path: str, tensors: Tensors | None) -> Desc:
    """A head over three levels: detection, or detection plus the branch of a task (oriented box angle, mask
    coefficients and prototypes, keypoints). The extra branch reads the same levels as the box branch."""
    kind = type(head)
    if kind not in _HEADS:
        raise ConversionError(
            f'{path}: head {kind.__name__} is not supported '
            '(detect, obb, segment, pose and classify only)'
        )
    end2end = head_kind_of(head) == ONE2ONE and getattr(head, 'one2one_cv2', None) is not None
    prefix = 'one2one_' if end2end else ''
    _dfl_check(head, path)
    attrs: dict[str, Any] = {
        'nc': int(head.nc),
        'nl': int(head.nl),
        'reg_max': int(head.reg_max),
        'end2end': end2end,
        'strides': [int(s) for s in head.stride.tolist()],
        'box_branch': f'{prefix}cv2',
        'cls_branch': f'{prefix}cv3',
    }
    kids = {
        f'{prefix}cv2': getattr(head, f'{prefix}cv2'),
        f'{prefix}cv3': getattr(head, f'{prefix}cv3'),
    }
    task = _HEADS[kind]
    if task == 'obb':
        if int(head.ne) != 1:
            raise ConversionError(
                f'{path}: an OBB head with {head.ne} extra values is not supported'
            )
        # YOLO11's `OBB` shifts a sigmoid, `(sigmoid - 0.25) * pi`; YOLO26's `OBB26` uses the raw value.
        attrs['ne'] = 1
        attrs['angle_branch'] = f'{prefix}cv4'
        attrs['angle'] = 'raw' if kind is OBB26 else 'sigmoid_shifted'
        kids[f'{prefix}cv4'] = getattr(head, f'{prefix}cv4')
    elif task == 'segment':
        # A mask-coefficient branch `cv4` (three convolutions, `nm` outputs) beside the box and class
        # branches, and the prototype module `proto`, run once per image over the first level (`Proto`) or
        # over all three (`Proto26`); there is no one-to-one copy of it.
        attrs.update({'nm': int(head.nm), 'npr': int(head.npr), 'mask_branch': f'{prefix}cv4'})
        kids[f'{prefix}cv4'] = getattr(head, f'{prefix}cv4')
        kids['proto'] = head.proto
    elif task == 'pose':
        attrs.update(_pose_attrs(head, kind, prefix, path, kids))
    return {
        'type': kind.__name__,
        'attrs': attrs,
        'children': {n: describe_module(c, f'{path}.{n}', tensors) for n, c in kids.items()},
    }


def _pose_attrs(head: Any, kind: type, prefix: str, path: str, kids: dict[str, Any]) -> dict:
    """The keypoint branch: `Pose` has one three-convolution branch `cv4`; `Pose26` a two-convolution trunk
    `cv4` and a 1x1 output `cv4_kpts` (its `cv4_sigma` and flow model are training only). The decode differs:
    `Pose.kpts_decode` is `(raw * 2 + (anchor - 0.5)) * stride`, `Pose26.kpts_decode` `(raw + anchor) * stride`
    with the anchor at the cell centre, so YOLO26's raw value is the offset from the centre."""
    shape = [int(v) for v in head.kpt_shape]
    if len(shape) != 2 or shape[0] < 1 or shape[1] not in (2, 3):
        raise ConversionError(f'{path}: kpt_shape {shape} is not (keypoints, 2 or 3)')
    if int(head.nk) != shape[0] * shape[1]:
        raise ConversionError(f'{path}: nk {head.nk} disagrees with kpt_shape {shape}')
    kids[f'{prefix}cv4'] = getattr(head, f'{prefix}cv4')
    attrs: dict[str, Any] = {
        'kpt_shape': shape,
        'kpt_branch': f'{prefix}cv4',
        'kpt_tail': None,
        'kpt_form': 'plain' if kind is Pose26 else 'scaled',
    }
    if kind is Pose26:
        attrs['kpt_tail'] = f'{prefix}cv4_kpts'
        kids[f'{prefix}cv4_kpts'] = getattr(head, f'{prefix}cv4_kpts')
    return attrs


def _classify_head(head: Any, path: str, tensors: Tensors | None) -> Desc:
    """``Classify``: ``Conv`` to 1280 channels, global average pool, ``Linear`` (``Dropout(p=0.0)`` is identity)."""
    if type(head) is not Classify:
        raise ConversionError(f'{path}: the last layer is {type(head).__name__}, not Classify')
    if float(head.drop.p) != 0.0:
        raise ConversionError(f'{path}.drop: dropout {head.drop.p} is not the identity')
    pool: Any = head.pool
    if not isinstance(pool, nn.AdaptiveAvgPool2d) or _pair(pool.output_size) != [1, 1]:
        raise ConversionError(f'{path}.pool: only AdaptiveAvgPool2d(1) is supported')
    if head.linear.in_features != head.conv.conv.out_channels:
        raise ConversionError(f'{path}: the linear layer does not read the convolution')
    attrs = {'nc': int(head.linear.out_features), 'c_hidden': int(head.conv.conv.out_channels)}
    kids = {'conv': head.conv, 'linear': head.linear}
    return {
        'type': 'Classify',
        'attrs': attrs,
        'children': {n: describe_module(c, f'{path}.{n}', tensors) for n, c in kids.items()},
    }


@dataclass(frozen=True)
class TaskInfo:
    """What a checkpoint's head says it does, and the head attributes that task needs."""

    task: str
    attrs: dict[str, Any]


_HEAD_TASKS: dict[type, tuple[str, tuple[str, ...]]] = {
    Detect: ('detect', ()),
    Segment: ('segment', ('nm', 'npr')),
    Segment26: ('segment', ('nm', 'npr')),
    Pose: ('pose', ('kpt_shape',)),
    Pose26: ('pose', ('kpt_shape',)),
    OBB: ('obb', ('ne',)),
    OBB26: ('obb', ('ne',)),
}


def read_task(model: Any) -> TaskInfo:
    """The task from the live head class (never from a file name), checked against ``model.task``.

    ``attrs``: ``nm`` and ``npr`` for segment, ``kpt_shape`` for pose, ``ne`` for obb, ``nc`` (the class
    count of the linear layer) for classify. A head class that is not one of these, or a ``model.task`` that
    disagrees with the head, is refused.
    """
    head = model.model[-1]
    if type(head) is Classify:
        task, attrs = 'classify', {'nc': int(head.linear.out_features)}
    elif type(head) in _HEAD_TASKS:
        task, names = _HEAD_TASKS[type(head)]
        attrs = {n: _plain(getattr(head, n)) for n in names}
    else:
        raise ConversionError(
            f'head class {type(head).__name__} has no task the converter can read'
        )
    declared = getattr(model, 'task', None)
    if declared is not None and declared != task:
        raise ConversionError(f'model.task is {declared!r} but the head class says {task!r}')
    return TaskInfo(task, attrs)


def _plain(value: Any) -> Any:
    return [int(v) for v in value] if isinstance(value, (tuple, list)) else int(value)


# Ultralytics' own names of the older families: its `yolov5` yaml is the anchor-free "u" form.
_FAMILY_NAMES = {'yolov5': 'yolov5u'}
# The families Ultralytics ships a P6 yaml of (`cfg/models/v5/yolov5-p6.yaml`, `cfg/models/v8/yolov8-p6.yaml`);
# the seg and pose P6 yamls and every other family's are refused: their heads read three levels here.
P6_FAMILIES = ('yolov5u', 'yolov8')
# `(depth_multiple, width_multiple)` of the scales of a family whose checkpoint keeps no `scale` (a model
# trained before the yaml named one): the scale a checkpoint states by its multiples. Constants of the yamls
# `cfg/models/v8/yolov8.yaml` and `cfg/models/v5/yolov5.yaml` of Ultralytics 8.4.220.
_MULTIPLES: dict[str, dict[tuple[float, float], str]] = {
    'yolov8': {(0.33, 0.25): 'n', (0.33, 0.5): 's', (0.67, 0.75): 'm', (1.0, 1.0): 'l', (1.0, 1.25): 'x'},
    'yolov5u': {(0.33, 0.25): 'n', (0.33, 0.5): 's', (0.67, 0.75): 'm', (1.0, 1.0): 'l', (1.33, 1.25): 'x'},
}  # fmt: skip
# the P6 yamls keep the scales of their family
_MULTIPLES.update({f'{name}-p6': scales for name, scales in list(_MULTIPLES.items())})


def family_of(model: Any) -> str:
    """``yolo26`` from a ``yolo26s.yaml`` file name, ``yolov8-p6`` from ``yolov8s-p6.yaml``; a model with no
    recognisable one is refused.

    The file name may be a path (a checkpoint keeps the path of the yaml it was trained from).
    """
    name = Path(str(model.yaml.get('yaml_file', ''))).name
    match = _FAMILY.match(name)
    if match is None:
        raise ConversionError(
            f'cannot name the family from yaml_file {model.yaml.get("yaml_file")!r}'
        )
    base = _FAMILY_NAMES.get(match.group(1), match.group(1))
    if not match.group('p6'):
        return base
    if base not in P6_FAMILIES:
        raise ConversionError(
            f'cannot name the family from yaml_file {model.yaml.get("yaml_file")!r}'
        )
    return f'{base}-p6'


def scale_of(model: Any, family: str) -> str:
    """The scale of ``model``: the yaml's own ``scale``, else the one its depth and width multiples name."""
    stated = str(model.yaml.get('scale', ''))
    if stated:
        return stated
    multiples = (
        round(float(model.yaml.get('depth_multiple', 0)), 2),
        round(float(model.yaml.get('width_multiple', 0)), 2),
    )
    scale = _MULTIPLES.get(family, {}).get(multiples)
    if scale is None:
        raise ConversionError(
            f'{family} with depth and width multiples {multiples} is not one of its scales '
            f'{sorted(_MULTIPLES.get(family, {}).values())}'
        )
    return scale


def class_names(model: Any) -> list[str]:
    names = model.names
    if sorted(names) != list(range(len(names))):
        raise ConversionError('class ids are not 0..n-1')
    return [str(names[i]) for i in range(len(names))]


_MODELS: dict[str, type] = {
    'detect': DetectionModel,
    'obb': OBBModel,
    'classify': ClassificationModel,
    'segment': SegmentationModel,
    'pose': PoseModel,
}
CONVERTED_TASKS = tuple(_MODELS)
_HEAD_TYPES = {
    'detect': ('Detect',),
    'obb': ('OBB', 'OBB26'),
    'classify': ('Classify',),
    'segment': ('Segment', 'Segment26'),
    'pose': ('Pose', 'Pose26'),
}


def _postprocess(task: str, head: Desc) -> Desc:
    """How the served answer is made from the head: the recipe ``model.json`` records."""
    if task == 'classify':
        return {'kind': 'softmax', 'max_det': 0, 'agnostic': False}
    if head['attrs']['end2end']:
        return {'kind': 'topk', 'max_det': MAX_DET, 'agnostic': False}
    # Detect, segment and pose serve class-agnostic NMS (one object, one class: `export_kwargs` of
    # `src/domain/model_families.py`); an oriented box keeps Ultralytics' predict default, class-aware,
    # so the class offset of `non_max_suppression` is part of the contract.
    return {
        'kind': 'nms',
        'max_det': MAX_DET,
        'conf': NMS_CONF,
        'iou': NMS_IOU,
        'agnostic': task != 'obb',
    }


def describe_model(model: Any, imgsz: int, with_tensors: bool = True) -> tuple[Desc, Tensors]:
    """``(spec, tensors)`` of a loaded (unfused, eval) model; ``tensors`` empty when not wanted."""
    info = read_task(model)
    if info.task not in _MODELS or type(model) is not _MODELS[info.task]:
        raise ConversionError(
            f'task {info.task} {info.attrs} is read, but only {", ".join(CONVERTED_TASKS)} models '
            f'are converted ({type(model).__name__})'
        )
    net: Any = model
    tensors: Tensors | None = {} if with_tensors else None
    layers: list[Desc] = []
    for index, m in enumerate(net.model):
        if m.i != index:
            raise ConversionError(f'layer {index} reports index {m.i}')
        path = f'model.{index}'
        if index < len(net.model) - 1:
            desc = describe_module(m, path, tensors)
        elif info.task == 'classify':
            desc = _classify_head(m, path, tensors)
        else:
            desc = _head(m, path, tensors)
        layers.append({'index': index, 'from': m.f, **desc})
    if layers[-1]['type'] not in _HEAD_TYPES[info.task]:
        raise ConversionError(f'the last layer is not a {info.task} head')
    spec: Desc = {
        'family': family_of(net),
        'scale': scale_of(net, family_of(net)),
        'input': {
            'size': [imgsz, imgsz],
            'channels': int(net.yaml.get('channels', net.yaml.get('ch', 3))),
        },
        'postprocess': _postprocess(info.task, layers[-1]),
        'layers': layers,
    }
    return spec, tensors or {}
