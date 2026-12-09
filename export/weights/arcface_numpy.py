"""A NumPy forward of ArcFace IResNet-50 (``w600k_r50``), built only from ``model.json``'s ``spec`` and the
safetensors tensors (plan section 6.6).

Nothing here imports ONNX or a framework; the Rust ``reference`` module of ``faces_rs`` mirrors it op by op.
The network over a 112 x 112 aligned face:

- stem: ``conv3x3`` (batch norm folded in the source graph) and a per-channel ``PReLU``;
- stages of ``IBasicBlock``: ``x + conv2(prelu(conv1(bn(x))))``, where ``bn`` is the block's own batch norm,
  kept as a per-channel scale and shift (a batch norm ahead of a padded convolution cannot be folded into it:
  the padding would no longer be zero), the first block of every stage has stride 2 and a 1 x 1 strided
  convolution as its shortcut;
- the classifier: the last stage's batch norm, a flatten and one fully connected layer, then the batch norm of
  the embedding; the converter folded both batch norms into the layer, so the file holds one weight
  ``fc.weight [512, 512, 7, 7]`` (the source's flatten order: channel, row, column) and ``fc.bias``.

The pixel input is ``(v - 127.5) / 255`` ("centred"); the source's ``(v - 127.5) / 127.5`` is that times 2,
folded into the first convolution. The output is the raw 512-value embedding (the frame engine normalises it).

Sources: insightface ``recognition/arcface_torch/backbones/iresnet.py`` (``IBasicBlock``, ``IResNet``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from weights.common import ConversionError
from weights.scrfd_numpy import conv_shapes
from weights.yolo_numpy import conv2d


Spec = Mapping[str, Any]
Tensors = Mapping[str, np.ndarray]
_F32 = np.float32


def block_names(spec: Spec) -> list[str]:
    """``layer<stage>.<block>`` of every block, in order."""
    return [
        f'layer{i + 1}.{j}'
        for i, stage in enumerate(spec['stages'])
        for j in range(stage['blocks'])
    ]


def expected_shapes(spec: Spec) -> dict[str, tuple[int, ...]]:
    """Every tensor the spec needs, with its shape (nothing else is expected in the file)."""
    shapes: dict[str, tuple[int, ...]] = {}
    c = spec['stem']
    conv_shapes(shapes, 'stem', c, 3, 3)
    shapes['stem.prelu'] = (c,)
    for i, stage in enumerate(spec['stages']):
        planes = stage['planes']
        for j in range(stage['blocks']):
            name = f'layer{i + 1}.{j}'
            shapes[f'{name}.bn.scale'] = shapes[f'{name}.bn.shift'] = (c,)
            conv_shapes(shapes, f'{name}.conv1', planes, c, 3)
            shapes[f'{name}.prelu'] = (planes,)
            conv_shapes(shapes, f'{name}.conv2', planes, planes, 3)
            if j == 0:
                conv_shapes(shapes, f'{name}.shortcut', planes, c, 1)
            c = planes
    side = spec['final_map']
    shapes['fc.weight'] = (spec['embedding'], c, side[0], side[1])
    shapes['fc.bias'] = (spec['embedding'],)
    return shapes


def prelu(x: np.ndarray, slope: np.ndarray) -> np.ndarray:
    return np.where(x < 0, x * slope.reshape(1, -1, 1, 1), x).astype(_F32)


class ArcfaceNumpy:
    """``run(image)`` returns the stem, every block and the embedding."""

    def __init__(self, spec: Spec, tensors: Tensors) -> None:
        self.spec = spec
        self.t = tensors

    def _conv(self, x: np.ndarray, name: str, stride: int = 1) -> np.ndarray:
        w = self.t[f'{name}.weight']
        pad = w.shape[2] // 2
        return conv2d(x, w, self.t[f'{name}.bias'], (stride, stride), (pad, pad), 1)

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """``image``: ``uint8`` ``[B, 3, 112, 112]`` RGB."""
        size = self.spec['input_size']
        if image.dtype != np.uint8 or image.ndim != 4 or list(image.shape[1:]) != [3, *size]:
            raise ConversionError(f'the input is uint8 [B, 3, {size[0]}, {size[1]}]')
        record: dict[str, np.ndarray] = {}
        x = ((image.astype(_F32) - _F32(127.5)) / _F32(255)).astype(_F32)
        x = prelu(self._conv(x, 'stem'), self.t['stem.prelu'])
        record['stem'] = x
        for name in block_names(self.spec):
            scale = self.t[f'{name}.bn.scale'].reshape(1, -1, 1, 1)
            shift = self.t[f'{name}.bn.shift'].reshape(1, -1, 1, 1)
            down = f'{name}.shortcut.weight' in self.t
            stride = 2 if down else 1
            a = prelu(self._conv(x * scale + shift, f'{name}.conv1'), self.t[f'{name}.prelu'])
            b = self._conv(a, f'{name}.conv2', stride)
            x = b + (self._conv(x, f'{name}.shortcut', stride) if down else x)
            record[name] = x
        weight = self.t['fc.weight'].astype(np.float64)
        flat = np.einsum('bchw,ochw->bo', x.astype(np.float64), weight)
        record['output'] = (flat + self.t['fc.bias']).astype(_F32)
        return record
