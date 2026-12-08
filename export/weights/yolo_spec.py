"""The graph of a live Ultralytics detection model as ``model.json`` ``spec`` data, plus its folded tensors.

The pickled module attributes define the graph, not the YAML the model was built from (a trained model's
``yaml`` can disagree with its modules after edits), so every module is read from the live object: its class,
the attributes the forward pass uses, its children. A module class that is not on the list below raises
``ConversionError`` naming the module path; there is no fallback. Batch norm is folded into the preceding
convolution here (``common.fold_batch_norm``, float64 arithmetic), so the written tensors are what the engine
runs and the numeric check against the unfolded source model proves the fold too.

Sources: Ultralytics 8.4.220 ``nn/modules/{conv,block,head}.py`` and ``nn/tasks.py`` (``DetectionModel``,
``parse_model``); ``src/domain/model_families.py`` for the head kind and the served post-processing recipe.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from ultralytics.nn.modules.block import C2PSA, SPPF, Attention, Bottleneck, C3k, C3k2, PSABlock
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
from ultralytics.nn.tasks import DetectionModel

from src.domain.model_families import MAX_DET, NMS_CONF, NMS_IOU, ONE2ONE, head_kind_of
from weights.common import ConversionError, fold_batch_norm


Tensors = dict[str, np.ndarray]
Desc = dict[str, Any]
_FAMILY = re.compile(r'^(yolo(?:v)?\d+)[a-z]*(?:u)?\.ya?ml$')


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
    nn.Sequential: _container,
    nn.ModuleList: _container,
    Bottleneck: _with(lambda m: {'add': bool(m.add)}, 'cv1', 'cv2'),
    C3k: _with(lambda _m: {}, 'cv1', 'cv2', 'cv3', 'm'),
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


def _head(head: Any, path: str, tensors: Tensors | None) -> Desc:
    if type(head) is not Detect:
        raise ConversionError(f'{path}: head {type(head).__name__} is not supported (detect only)')
    end2end = head_kind_of(head) == ONE2ONE and getattr(head, 'one2one_cv2', None) is not None
    prefix = 'one2one_' if end2end else ''
    if head.reg_max > 1:
        dfl_module: Any = head.dfl
        dfl = dfl_module.conv.weight.detach().cpu().reshape(-1)
        if not torch.equal(dfl, torch.arange(head.reg_max, dtype=dfl.dtype)):
            raise ConversionError(f'{path}.dfl: the integral weights are not 0..reg_max-1')
    elif not isinstance(head.dfl, nn.Identity):
        raise ConversionError(f'{path}.dfl: reg_max 1 needs an identity DFL')
    attrs = {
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
    return {
        'type': 'Detect',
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


def family_of(model: Any) -> str:
    """``yolo26`` from a ``yolo26s.yaml`` file name; a model with no recognisable one is refused."""
    match = _FAMILY.match(str(model.yaml.get('yaml_file', '')))
    if match is None:
        raise ConversionError(
            f'cannot name the family from yaml_file {model.yaml.get("yaml_file")!r}'
        )
    return match.group(1)


def class_names(model: Any) -> list[str]:
    names = model.names
    if sorted(names) != list(range(len(names))):
        raise ConversionError('class ids are not 0..n-1')
    return [str(names[i]) for i in range(len(names))]


def describe_model(model: Any, imgsz: int, with_tensors: bool = True) -> tuple[Desc, Tensors]:
    """``(spec, tensors)`` of a loaded (unfused, eval) detection model; ``tensors`` empty when not wanted."""
    info = read_task(model)
    if info.task != 'detect' or type(model) is not DetectionModel:
        raise ConversionError(
            f'task {info.task} {info.attrs} is read, but only detect models are converted '
            f'({type(model).__name__})'
        )
    net: Any = model
    tensors: Tensors | None = {} if with_tensors else None
    layers: list[Desc] = []
    for index, m in enumerate(net.model):
        if m.i != index:
            raise ConversionError(f'layer {index} reports index {m.i}')
        path = f'model.{index}'
        desc = (
            _head(m, path, tensors)
            if index == len(net.model) - 1
            else describe_module(m, path, tensors)
        )
        layers.append({'index': index, 'from': m.f, **desc})
    head = layers[-1]['attrs']
    if layers[-1]['type'] != 'Detect':
        raise ConversionError('the last layer is not a Detect head')
    post = (
        {'kind': 'topk', 'max_det': MAX_DET, 'agnostic': False}
        if head['end2end']
        else {'kind': 'nms', 'max_det': MAX_DET, 'conf': NMS_CONF, 'iou': NMS_IOU, 'agnostic': True}
    )
    spec: Desc = {
        'family': family_of(net),
        'scale': str(net.yaml.get('scale', '')),
        'input': {
            'size': [imgsz, imgsz],
            'channels': int(net.yaml.get('channels', net.yaml.get('ch', 3))),
        },
        'postprocess': post,
        'layers': layers,
    }
    return spec, tensors or {}
