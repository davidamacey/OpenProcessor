"""Tiny synthetic stand-ins for the insightface graphs (SCRFD 10G detector, ArcFace IResNet recogniser): random
weights, never a real checkpoint, built with the node order, operators, attributes and numeric tensor names of
the published exports so that ``weights.scrfd`` and ``weights.arcface`` read them exactly as they read the real
files. Only the widths and depths are small.

SCRFD: 64 x 64 input, a stem of 4, 4 and 6 channels, four stages of 6, 8, 8 and 12 channels (blocks 1, 2, 1, 1),
a neck of 6 channels and a head of two 8-channel convolutions per level, two anchors per cell. ``batched``
chooses the engine's graph (``[batch, anchors, c]`` outputs named ``score_8`` ...) or the original (flat
``[anchors, c]`` outputs, a batch of one, ``Transpose`` to ``[2, 3, 0, 1]``).

ArcFace: 32 x 32 input, a stem of 4 channels, four stages of 4, 6, 8 and 10 channels (blocks 1, 2, 1, 1), an
embedding of 12 values over a 2 x 2 map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


_F32 = np.float32


@dataclass
class _Builder:
    rng: np.random.Generator
    nodes: list[Any] = field(default_factory=list)
    inits: list[Any] = field(default_factory=list)
    count: int = 0

    def name(self, stem: str = 't') -> str:
        self.count += 1
        return f'{stem}{self.count}'

    def const(self, array: np.ndarray, stem: str = 'w') -> str:
        name = self.name(stem)
        self.inits.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def weights(self, oc: int, ic: int, k: int, gain: float = 1.1) -> tuple[str, str]:
        w = (self.rng.standard_normal((oc, ic, k, k)) * (gain / np.sqrt(ic * k * k))).astype(_F32)
        b = (self.rng.standard_normal(oc) * 0.1).astype(_F32)
        return self.const(w), self.const(b)

    def conv(self, x: str, oc: int, ic: int, k: int, stride: int = 1, gain: float = 1.1) -> str:
        w, b = self.weights(oc, ic, k, gain)
        out = self.name()
        self.nodes.append(
            helper.make_node(
                'Conv',
                [x, w, b],
                [out],
                name=f'Conv_{self.count}',
                dilations=[1, 1],
                group=1,
                kernel_shape=[k, k],
                pads=[k // 2] * 4,
                strides=[stride, stride],
            )
        )
        return out

    def op(self, kind: str, inputs: list[str], out: str | None = None, **attrs: Any) -> str:
        out = out or self.name()
        self.nodes.append(
            helper.make_node(kind, inputs, [out], name=f'{kind}_{self.count}', **attrs)
        )
        return out

    def model(
        self, inp: tuple[str, list[Any]], outputs: list[tuple[str, list[Any]]], opset: int
    ) -> onnx.ModelProto:
        graph = helper.make_graph(
            self.nodes,
            'tiny',
            [helper.make_tensor_value_info(inp[0], TensorProto.FLOAT, inp[1])],
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs],
            self.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        return model


# ------------------------------------------------------------------------------------------------ SCRFD


@dataclass(frozen=True)
class ScrfdConfig:
    size: int = 64
    stem: tuple[int, ...] = (4, 4, 6)
    stages: tuple[tuple[int, int], ...] = ((1, 6), (2, 8), (1, 8), (1, 12))  # (blocks, planes)
    neck: int = 6
    tower: int = 2
    feat: int = 8
    anchors: int = 2
    seed: int = 5


def build_scrfd(cfg: ScrfdConfig = ScrfdConfig(), *, batched: bool = True) -> onnx.ModelProto:
    b = _Builder(np.random.default_rng(cfg.seed))
    x = 'input.1'
    ic = 3
    for i, oc in enumerate(cfg.stem):
        x = b.op('Relu', [b.conv(x, oc, ic, 3, 2 if i == 0 else 1)])
        ic = oc
    x = b.op('MaxPool', [x], ceil_mode=0, kernel_shape=[2, 2], pads=[0, 0, 0, 0], strides=[2, 2])
    outs = []
    for s, (blocks, planes) in enumerate(cfg.stages):
        for j in range(blocks):
            down = j == 0 and s > 0
            a = b.op('Relu', [b.conv(x, planes, ic, 3, 2 if down else 1)])
            c = b.conv(a, planes, planes, 3)
            if down:
                pooled = b.op(
                    'AveragePool',
                    [x],
                    ceil_mode=1,
                    kernel_shape=[2, 2],
                    pads=[0, 0, 0, 0],
                    strides=[2, 2],
                )
                short = b.conv(pooled, planes, ic, 1)
            else:
                short = x
            x = b.op('Relu', [b.op('Add', [c, short])])
            ic = planes
        outs.append((x, planes))
    ch = cfg.neck
    lat = [b.conv(t, ch, c, 1) for t, c in outs[-3:]]

    def up(t: str, target: str) -> str:
        """Nearest ``Resize`` of ``t`` to the spatial size of ``target``, the way the exporter writes it: the
        sizes are computed from two ``Shape`` nodes (these carry no weights and the converter skips them)."""
        index = [b.const(np.asarray(i, np.int64), 'index') for i in (2, 3)]
        parts = []
        for at in index:
            g = b.op('Gather', [b.op('Shape', [target]), at], axis=0)
            parts.append(b.op('Unsqueeze', [g], axes=[0]))
        lead = b.op(
            'Slice',
            [b.op('Shape', [t])] + [b.const(np.asarray([v], np.int64), 'sl') for v in (0, 2, 0)],
        )
        sizes = b.op('Concat', [lead, *parts], axis=0)
        empty = b.const(np.zeros(0, _F32), 'empty')
        return b.op(
            'Resize',
            [t, empty, empty, sizes],
            coordinate_transformation_mode='asymmetric',
            cubic_coeff_a=-0.75,
            mode='nearest',
            nearest_mode='floor',
        )

    mid = b.op('Add', [lat[1], up(lat[2], lat[1])])
    top = b.op('Add', [lat[0], up(mid, lat[0])])
    fpn = [b.conv(top, ch, ch, 3), b.conv(mid, ch, ch, 3), b.conv(lat[2], ch, ch, 3)]
    p1 = b.op('Add', [fpn[1], b.conv(fpn[0], ch, ch, 3, 2)])
    p2 = b.op('Add', [fpn[2], b.conv(p1, ch, ch, 3, 2)])
    feats = [fpn[0], b.conv(p1, ch, ch, 3), b.conv(p2, ch, ch, 3)]
    names: dict[str, str] = {}
    for level, f in enumerate(feats):
        stride = 8 << level
        t = f
        ic = ch
        for _ in range(cfg.tower):
            t = b.op('Relu', [b.conv(t, cfg.feat, ic, 3)])
            ic = cfg.feat
        # Output convolutions of a trained head are small: distances of a few strides, not hundreds.
        cls = b.conv(t, cfg.anchors, ic, 3, gain=0.6)
        reg = b.conv(t, 4 * cfg.anchors, ic, 3, gain=0.3)
        scale = b.const(np.asarray(0.7 + 0.2 * level, dtype=_F32), 'scale')
        reg = b.op('Mul', [reg, scale])
        kps = b.conv(t, 10 * cfg.anchors, ic, 3, gain=0.3)

        def flat(src: str, per: int, name: str, sigmoid: bool = False) -> None:
            perm = [0, 2, 3, 1] if batched else [2, 3, 0, 1]
            shape = [0, -1, per] if batched else [-1, per]
            tr = b.op('Transpose', [src], perm=perm)
            out = name if batched and not sigmoid else None
            r = b.op('Reshape', [tr, b.const(np.asarray(shape, np.int64), 'shape')], out)
            names[name] = r
            if sigmoid:
                names[name] = b.op('Sigmoid', [r], name if batched else None)

        flat(cls, 1, f'score_{stride}', sigmoid=True)
        flat(reg, 4, f'bbox_{stride}')
        flat(kps, 10, f'kps_{stride}')
    order = [f'{k}_{s}' for k in ('score', 'bbox', 'kps') for s in (8, 16, 32)]
    width = {'score': 1, 'bbox': 4, 'kps': 10}
    if batched:
        shapes = [(names[n], ['batch', None, width[n.split('_')[0]]]) for n in order]
        return b.model(('input.1', ['batch', 3, cfg.size, cfg.size]), shapes, 11)
    shapes = [(names[n], [None, width[n.split('_')[0]]]) for n in order]
    return b.model(('input.1', [1, 3, cfg.size, cfg.size]), shapes, 11)


# ---------------------------------------------------------------------------------------------- ArcFace


@dataclass(frozen=True)
class ArcfaceConfig:
    size: int = 32
    stem: int = 4
    stages: tuple[tuple[int, int], ...] = ((1, 4), (2, 6), (1, 8), (1, 10))  # (blocks, planes)
    embedding: int = 12
    seed: int = 9


def build_arcface(cfg: ArcfaceConfig = ArcfaceConfig()) -> onnx.ModelProto:
    b = _Builder(np.random.default_rng(cfg.seed))
    rng = b.rng

    def bn(x: str, c: int) -> str:
        params = [
            (1 + 0.3 * rng.standard_normal(c)).astype(_F32),
            (0.2 * rng.standard_normal(c)).astype(_F32),
            (0.3 * rng.standard_normal(c)).astype(_F32),
            (0.5 + rng.random(c)).astype(_F32),
        ]
        return b.op(
            'BatchNormalization',
            [x, *(b.const(p, 'bn') for p in params)],
            epsilon=9.999999747378752e-06,
            momentum=0.8999999761581421,
        )

    def prelu(x: str, c: int) -> str:
        slope = (0.25 * rng.standard_normal((c, 1, 1))).astype(_F32)
        return b.op('PRelu', [x, b.const(slope, 'slope')])

    x = prelu(b.conv('input', cfg.stem, 3, 3), cfg.stem)
    ic = cfg.stem
    for blocks, planes in cfg.stages:
        for j in range(blocks):
            stride = 2 if j == 0 else 1
            t = bn(x, ic)
            a = prelu(b.conv(t, planes, ic, 3), planes)
            c = b.conv(a, planes, planes, 3, stride)
            short = b.conv(x, planes, ic, 1, stride) if stride == 2 else x
            x = b.op('Add', [c, short])
            ic = planes
    side = cfg.size // 16
    x = bn(x, ic)
    x = b.op('Flatten', [x], axis=1)
    w = (rng.standard_normal((cfg.embedding, ic * side * side)) * 0.2).astype(_F32)
    bias = (rng.standard_normal(cfg.embedding) * 0.1).astype(_F32)
    x = b.op('Gemm', [x, b.const(w, 'fc'), b.const(bias, 'fcb')], alpha=1.0, beta=1.0, transB=1)
    out = bn(x, cfg.embedding)
    b.nodes[-1].output[0] = 'output'
    del out
    return b.model(('input', ['None', 3, cfg.size, cfg.size]), [('output', [1, cfg.embedding])], 15)
