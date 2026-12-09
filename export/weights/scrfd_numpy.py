"""A NumPy forward of SCRFD 10G (``scrfd_10g_bnkps``), built only from ``model.json``'s ``spec`` and the
safetensors tensors (plan section 6.6).

Nothing here imports ONNX or a framework: it is the converter's proof that the file alone reproduces the source
graph, and the Rust ``reference`` module of ``faces_rs`` mirrors it op by op. The network is a ResNet-V1e
backbone, a PAFPN neck and a three-level head of shared-width convolution towers:

- stem: ``conv3x3`` (stride 2), ``conv3x3``, ``conv3x3``, each with ReLU, then a 2 x 2 max pool at stride 2;
- stages of basic blocks, ``relu(conv2(relu(conv1(x))) + shortcut(x))``; the first block of a stage after the
  first has stride 2 and its shortcut is a 2 x 2 average pool followed by a 1 x 1 convolution (batch norms are
  folded into the convolutions in the source graph already);
- neck: 1 x 1 laterals on the last three stage outputs, a top-down path with nearest upsampling, 3 x 3 output
  convolutions, a bottom-up path of stride-2 3 x 3 convolutions and two 3 x 3 convolutions;
- head, per level: three 3 x 3 convolutions with ReLU, then the class (sigmoid), box and keypoint
  convolutions; the box branch carries its learned scale in the weights (the converter folded it).

The pixel input is ``(v - 127.5) / 255`` ("centred"); the source's ``(v - 127.5) / 128`` is that times
``255 / 128``, folded into the first convolution. Outputs are the nine tensors of the shipped graph:
``[B, anchors, 1|4|10]`` per level, anchors ordered row, column, anchor of the cell.

Sources: insightface ``detection/scrfd`` (``scrfd_10g_bnkps.py``: ``ResNetV1e``, ``PAFPN``, ``SCRFDHead``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from weights.common import ConversionError
from weights.yolo_numpy import conv2d


Spec = Mapping[str, Any]
Tensors = Mapping[str, np.ndarray]
_F32 = np.float32
STRIDES = (8, 16, 32)


def conv_shapes(out: dict[str, tuple[int, ...]], name: str, oc: int, ic: int, k: int) -> None:
    out[f'{name}.weight'] = (oc, ic, k, k)
    out[f'{name}.bias'] = (oc,)


def block_names(spec: Spec) -> list[str]:
    """``layer<stage>.<block>`` of every basic block, in order."""
    return [
        f'layer{i + 1}.{j}'
        for i, stage in enumerate(spec['stages'])
        for j in range(stage['blocks'])
    ]


def expected_shapes(spec: Spec) -> dict[str, tuple[int, ...]]:
    """Every tensor the spec needs, with its shape (nothing else is expected in the file)."""
    shapes: dict[str, tuple[int, ...]] = {}
    ic = 3
    for i, oc in enumerate(spec['stem']):
        conv_shapes(shapes, f'stem.{i}', oc, ic, 3)
        ic = oc
    for i, stage in enumerate(spec['stages']):
        planes = stage['planes']
        for j in range(stage['blocks']):
            name = f'layer{i + 1}.{j}'
            conv_shapes(shapes, f'{name}.conv1', planes, ic, 3)
            conv_shapes(shapes, f'{name}.conv2', planes, planes, 3)
            if j == 0 and stage['stride'] == 2:
                conv_shapes(shapes, f'{name}.shortcut', planes, ic, 1)
            ic = planes
    neck = spec['neck']
    c = neck['channels']
    for i, cin in enumerate(neck['in']):
        conv_shapes(shapes, f'neck.lateral.{i}', c, cin, 1)
    for i in range(3):
        conv_shapes(shapes, f'neck.fpn.{i}', c, c, 3)
    for i in range(2):
        conv_shapes(shapes, f'neck.down.{i}', c, c, 3)
        conv_shapes(shapes, f'neck.pafpn.{i}', c, c, 3)
    head = spec['head']
    a = head['anchors']
    for level in range(3):
        ic = c
        for t in range(head['tower']):
            conv_shapes(shapes, f'head.{level}.tower.{t}', head['feat'], ic, 3)
            ic = head['feat']
        conv_shapes(shapes, f'head.{level}.cls', a, ic, 3)
        conv_shapes(shapes, f'head.{level}.reg', 4 * a, ic, 3)
        conv_shapes(shapes, f'head.{level}.kps', 10 * a, ic, 3)
    return shapes


def relu(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.maximum(x, _F32(0)), dtype=_F32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (_F32(0.5) * (_F32(1) + np.tanh(_F32(0.5) * x))).astype(_F32)  # no overflow in exp


def max_pool2(x: np.ndarray) -> np.ndarray:
    """``MaxPool(2, stride 2)``: floor mode, windows that do not fit are dropped."""
    n, c, h, w = x.shape
    return x[:, :, : h // 2 * 2, : w // 2 * 2].reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def avg_pool2(x: np.ndarray) -> np.ndarray:
    """``AveragePool(2, stride 2, ceil_mode=1)`` on a map of even sides (the only ones the engine runs)."""
    n, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ConversionError(f'the average pool of a block shortcut needs even sides, got {h}x{w}')
    pooled = x.reshape(n, c, h // 2, 2, w // 2, 2).mean(axis=(3, 5), dtype=np.float64)
    return pooled.astype(_F32)


def upsample_to(x: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour ``Resize`` (asymmetric, floor) of a map to ``hw``."""
    h, w = x.shape[2:]
    ys = (np.arange(hw[0]) * h // hw[0]).astype(np.int64)
    xs = (np.arange(hw[1]) * w // hw[1]).astype(np.int64)
    return x[:, :, ys][:, :, :, xs]


class ScrfdNumpy:
    """``run(image)`` returns the stem, every block, the neck outputs and the nine head tensors."""

    def __init__(self, spec: Spec, tensors: Tensors) -> None:
        self.spec = spec
        self.t = tensors

    def _conv(self, x: np.ndarray, name: str, stride: int = 1) -> np.ndarray:
        w = self.t[f'{name}.weight']
        pad = w.shape[2] // 2
        return conv2d(x, w, self.t[f'{name}.bias'], (stride, stride), (pad, pad), 1)

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """``image``: ``uint8`` ``[B, 3, H, W]`` RGB, ``H`` and ``W`` multiples of 32."""
        if image.dtype != np.uint8 or image.ndim != 4 or image.shape[1] != 3:
            raise ConversionError('the input is uint8 [B, 3, H, W]')
        if image.shape[2] % 32 or image.shape[3] % 32:
            raise ConversionError(f'the input sides must be multiples of 32, got {image.shape[2:]}')
        record: dict[str, np.ndarray] = {}
        x = ((image.astype(_F32) - _F32(127.5)) / _F32(255)).astype(_F32)
        for i in range(len(self.spec['stem'])):
            x = relu(self._conv(x, f'stem.{i}', 2 if i == 0 else 1))
        x = max_pool2(x)
        record['stem'] = x
        stage_out = []
        for i, stage in enumerate(self.spec['stages']):
            for j in range(stage['blocks']):
                name = f'layer{i + 1}.{j}'
                down = j == 0 and stage['stride'] == 2
                a = relu(self._conv(x, f'{name}.conv1', 2 if down else 1))
                b = self._conv(a, f'{name}.conv2')
                short = self._conv(avg_pool2(x), f'{name}.shortcut') if down else x
                x = relu(b + short)
                record[name] = x
            stage_out.append(x)
        feats = self._neck(stage_out[-3:])
        for i, f in enumerate(feats):
            record[f'neck.{i}'] = f
        for level, f in enumerate(feats):
            record.update(self._head(level, f))
        return record

    def _neck(self, ins: list[np.ndarray]) -> list[np.ndarray]:
        lat = [self._conv(f, f'neck.lateral.{i}') for i, f in enumerate(ins)]
        mid = lat[1] + upsample_to(lat[2], lat[1].shape[2:])
        top = lat[0] + upsample_to(mid, lat[0].shape[2:])
        fpn = [
            self._conv(top, 'neck.fpn.0'),
            self._conv(mid, 'neck.fpn.1'),
            self._conv(lat[2], 'neck.fpn.2'),
        ]
        p1 = fpn[1] + self._conv(fpn[0], 'neck.down.0', 2)
        p2 = fpn[2] + self._conv(p1, 'neck.down.1', 2)
        return [fpn[0], self._conv(p1, 'neck.pafpn.0'), self._conv(p2, 'neck.pafpn.1')]

    def _head(self, level: int, f: np.ndarray) -> dict[str, np.ndarray]:
        x = f
        for t in range(self.spec['head']['tower']):
            x = relu(self._conv(x, f'head.{level}.tower.{t}'))
        stride = STRIDES[level]
        out = {}
        for key, name, act in (
            ('score', 'cls', sigmoid),
            ('bbox', 'reg', None),
            ('kps', 'kps', None),
        ):
            y = self._conv(x, f'head.{level}.{name}')
            y = act(y) if act else y
            b, c, h, w = y.shape
            per_anchor = {'score': 1, 'bbox': 4, 'kps': 10}[key]
            out[f'{key}_{stride}'] = np.ascontiguousarray(
                y.transpose(0, 2, 3, 1).reshape(b, h * w * (c // per_anchor), per_anchor)
            )
        return out
