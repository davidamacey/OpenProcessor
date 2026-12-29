"""Tiny synthetic Ultralytics detectors for the converter and export tests: ``n`` graphs at 64 px with
random weights, batch-norm statistics and class biases, never a real checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel


SIZE = 64


def images() -> dict[str, np.ndarray]:
    """Two inputs of blocky patches: a flat noise image gives every anchor the same answer."""
    rng = np.random.default_rng(5)
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


def synthetic(
    cfg: str,
    nc: int = 2,
    seed: int = 0,
    kind: type = DetectionModel,
    task: str = 'detect',
    **kw: Any,
) -> Any:
    """A tiny model with random weights, batch-norm statistics and class biases."""
    torch.manual_seed(seed)
    model: Any = kind(cfg, ch=3, nc=nc, verbose=False, **kw)
    gen = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if 'dfl' in name:  # the integral weights are the fixed ramp 0..reg_max-1
            continue
        noise = torch.randn(p.shape, generator=gen)
        if p.ndim > 1:  # He scaling keeps the signal alive through the depth
            p.data = noise * (2.0 / p[0].numel()) ** 0.5
        else:  # batch-norm scales near one, shifts and conv biases small
            p.data = noise * 0.1 + (1.0 if name.endswith('bn.weight') else 0.0)
    for name, b in model.named_buffers():
        if name.endswith('running_mean'):
            b.data = torch.randn(b.shape, generator=gen) * 0.1
        elif name.endswith('running_var'):
            b.data = torch.rand(b.shape, generator=gen) + 0.5
    model.task = task
    return model.train(False)


def save(model: nn.Module, path: Path) -> Path:
    torch.save({'model': model, 'train_args': {'imgsz': SIZE}}, path)
    return path


def export_onnx(pt: Path, nms: bool) -> Path:
    """The Ultralytics ONNX export of ``pt``, with the head the product serves."""
    kw: dict[str, Any] = {
        'format': 'onnx',
        'imgsz': SIZE,
        'dynamic': True,
        'simplify': False,
        'device': 'cpu',
        'batch': 1,
    }
    kw.update(
        {'nms': True, 'agnostic_nms': True, 'iou': 0.7, 'conf': 0.25, 'max_det': 300}
        if nms
        else {'nms': False}
    )
    return Path(YOLO(str(pt)).export(**kw))
