"""A tiny synthetic checkpoint in the layout of the original YOLOv5 repository (``models.yolo.Model`` holding
``models.common`` modules and the anchor-based ``models.yolo.Detect``), written without that repository's code.

``torch.save`` pickles a class by ``cls.__module__`` and ``__qualname__`` and checks it imports back, so the
helper registers a fake ``models`` package whose classes are subclasses named as the repository names them. The
modules are Ultralytics' own (same attributes), the layer graph is the anchor-free YOLOv5u yaml's, and the head
is a hand-built ``Detect`` with anchors, strides and 1x1 output convolutions. Random weights, never a real model.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import ultralytics
import yaml
from torch import nn
from ultralytics.nn.modules import C3, SPP, SPPF, Bottleneck, Concat, Conv, Focus
from ultralytics.nn.tasks import DetectionModel


SIZE = 64
TINY = [
    0.5,
    0.03125,
    1024,
]  # scale `t`: the committed P6 fixture's, small enough for the 10 MB file limit
NC = 3
ANCHORS = (  # pixels, P3 to P5: yolov5 v7.0 models/yolov5s.yaml
    ((10, 13), (16, 30), (33, 23)),
    ((30, 61), (62, 45), (59, 119)),
    ((116, 90), (156, 198), (373, 326)),
)
# ultralytics/yolov5 v5.0 models/yolov5s.yaml backbone: Focus (space to depth, then a 3 x 3 convolution), repeats 3, 9, 9
# and SPP (pools 5, 9, 13) before the last C3; its head is the one of the later yamls
V5_BACKBONE = [
    [-1, 1, 'Focus', [64, 3]],
    [-1, 1, 'Conv', [128, 3, 2]],
    [-1, 3, 'C3', [128]],
    [-1, 1, 'Conv', [256, 3, 2]],
    [-1, 9, 'C3', [256]],
    [-1, 1, 'Conv', [512, 3, 2]],
    [-1, 9, 'C3', [512]],
    [-1, 1, 'Conv', [1024, 3, 2]],
    [-1, 1, 'SPP', [1024, [5, 9, 13]]],
    [-1, 3, 'C3', [1024, False]],
]
ANCHORS_P6 = (  # pixels, P3 to P6: yolov5 v7.0 models/hub/yolov5s6.yaml
    ((19, 27), (44, 40), (38, 94)),
    ((96, 68), (86, 152), (180, 137)),
    ((140, 301), (303, 264), (238, 542)),
    ((436, 615), (739, 380), (925, 792)),
)
_NAMES = {
    Conv: 'Conv',
    Bottleneck: 'Bottleneck',
    C3: 'C3',
    SPPF: 'SPPF',
    SPP: 'SPP',
    Focus: 'Focus',
    Concat: 'Concat',
}


def _register() -> dict[type, type]:
    """The repository-named subclasses, importable as ``models.common.<name>`` and ``models.yolo.<name>``."""
    common = sys.modules.setdefault('models.common', types.ModuleType('models.common'))
    yolo = sys.modules.setdefault('models.yolo', types.ModuleType('models.yolo'))
    models = sys.modules.setdefault('models', types.ModuleType('models'))
    models.common, models.yolo = common, yolo  # type: ignore[attr-defined]
    subs: dict[type, type] = {}
    for base, name in _NAMES.items():
        sub = type(name, (base,), {'__module__': 'models.common'})
        setattr(common, name, sub)
        subs[base] = sub
    detect = type('Detect', (nn.Module,), {'__module__': 'models.yolo'})
    model = type('Model', (nn.Module,), {'__module__': 'models.yolo'})
    yolo.Detect, yolo.Model = detect, model  # type: ignore[attr-defined]
    subs[nn.Module] = detect
    subs[nn.Sequential] = model
    return subs


def _randomise(module: nn.Module, gen: torch.Generator) -> None:
    for name, p in module.named_parameters():
        noise = torch.randn(p.shape, generator=gen)
        p.data = (
            noise * (2.0 / p[0].numel()) ** 0.5
            if p.ndim > 1
            else noise * 0.1 + (1.0 if name.endswith('bn.weight') else 0.0)
        )
    for name, b in module.named_buffers():
        if name.endswith('running_mean'):
            b.data = torch.randn(b.shape, generator=gen) * 0.1
        elif name.endswith('running_var'):
            b.data = torch.rand(b.shape, generator=gen) + 0.5


def synthetic(
    *,
    v5: bool = False,
    p6: bool = False,
    seed: int = 1,
    nc: int = NC,
    scale: str = 'n',
) -> tuple[Any, dict[str, Any]]:
    """``(model, checkpoint)``: an ``n``-scale model of the YOLOv5 yaml (``v5``: the v5.0 graph of ``models/yolov5s.yaml``,
    with the ``Focus`` stem, ``SPP`` and repeats 3/9/9; ``p6``: the four-level ``yolov5-p6.yaml`` graph; ``scale`` ``t`` is a still smaller width, depth 0.5 and
    width 1/32, which keeps a committed P6 fixture small) in the repository's pickle layout."""
    subs = _register()
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    cfg = 'v5/yolov5-p6.yaml' if p6 else 'v5/yolov5.yaml'
    with (Path(ultralytics.__file__).parent / 'cfg/models' / cfg).open() as handle:
        yaml_cfg = yaml.safe_load(handle)
    if v5:
        yaml_cfg['backbone'] = V5_BACKBONE
    yaml_cfg['scales']['t'] = TINY
    yaml_cfg['scale'], yaml_cfg['nc'] = scale, nc
    base: Any = DetectionModel(yaml_cfg, ch=3, nc=nc, verbose=False)
    taps: list[int] = list(base.model[-1].f)
    layers: list[Any] = list(base.model[:-1])
    for i, m in enumerate(layers):
        for sub in m.modules():
            if type(sub) in _NAMES:
                sub.__class__ = subs[type(sub)]
        m.i, m.f, m.type = i, base.model[i].f, type(m).__name__
    chans = [layers[j].cv3.conv.out_channels for j in taps]
    detect: Any = subs[nn.Module]()
    detect.nc, detect.no, detect.nl, detect.na = nc, nc + 5, len(taps), 3
    detect.m = nn.ModuleList(nn.Conv2d(c, detect.no * detect.na, 1) for c in chans)
    stride = torch.tensor([8.0, 16.0, 32.0, 64.0][: len(taps)])
    detect.stride = stride
    anchors = ANCHORS_P6 if p6 else ANCHORS
    detect.register_buffer('anchors', torch.tensor(anchors).float() / stride.view(-1, 1, 1))
    detect.inplace, detect.i, detect.f, detect.type = True, len(layers), taps, 'models.yolo.Detect'
    model: Any = subs[nn.Sequential]()
    model.model = nn.Sequential(*layers, detect)
    for m in model.model:
        _randomise(m, gen)
    for conv in detect.m:  # objectness and class biases high enough that boxes pass the 0.25 floor
        bias = conv.bias.data.view(detect.na, detect.no)
        bias[:, 4] = 1.0
        bias[:, 5:] = torch.randn(detect.na, nc, generator=gen) * 1.5
        conv.weight.data *= 5.0
    depth, width, _ = TINY if scale == 't' else {'n': (0.33, 0.25, 0)}[scale]
    model.yaml = {'nc': nc, 'ch': 3, 'depth_multiple': depth, 'width_multiple': width}
    model.names = [f'class_{i}' for i in range(nc)]
    model.stride, model.save = (
        stride,
        [6, 4, 10, 14, 17, 20],
    )  # unused: the converter runs the layers by `f`
    model = model.train(False).half()
    return model, {
        'epoch': -1,
        'best_fitness': np.array([0.5]),  # the v5.0 trainer saves its fitness as a NumPy array
        'model': model,
        'ema': None,
        'opt': {'imgsz': SIZE, 'epochs': 1},
    }


def save(checkpoint: dict[str, Any], path: Path) -> Path:
    torch.save(checkpoint, path)
    return path
