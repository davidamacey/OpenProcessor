"""Tiny synthetic stand-ins for the PP-OCRv6 medium detector and recogniser ONNX graphs: random weights, never
a real checkpoint, built with the operators, attributes and constants the Paddle2ONNX exports have (a ``Conv`` with
its bias as an input in the detector and as a following ``Add`` of a ``[1, C, 1, 1]`` constant in the recogniser,
``SAME_UPPER`` 2 x 2 convolutions and pool in the stem, the five-node erf GELU, squeeze-excite with ``HardSigmoid``,
``Resize`` by nearest neighbour, ``ConvTranspose``, batch norms, ``Identity`` copies and the ``Shape`` and
``Slice`` glue of the recogniser's reshapes) so that ``weights.ppocr`` reads them exactly as it reads the real
files. Only the sizes are small.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SQRT2 = float(np.float32(2**0.5))
HARD_ALPHA = float(np.float32(0.1666667))

DET_BLOCKS = (
    (12, 16, 12, (1, 1), 4, True),
    (12, 16, 16, (2, 2), 0, False),
    (16, 24, 16, (1, 1), 4, True),
    (16, 24, 24, (2, 2), 0, False),
    (24, 32, 24, (1, 1), 8, True),
    (24, 32, 32, (2, 2), 0, False),
    (32, 40, 32, (1, 1), 8, True),
)
REC_BLOCKS = (
    (12, 16, 12, (1, 1), 4, True),
    (12, 16, 16, (2, 1), 0, False),
    (16, 24, 16, (1, 1), 4, True),
    (16, 24, 24, (2, 1), 0, False),
    (24, 32, 24, (1, 1), 0, True),
)
STEM = (8, 4, 8, 8)
PRE = 12


@dataclass
class _B:
    rng: np.random.Generator
    nodes: list[Any] = field(default_factory=list)
    inits: list[Any] = field(default_factory=list)
    count: int = 0
    add_style: bool = False  # conv biases as a following Add (the recogniser's export)
    identities: bool = False

    def name(self, stem: str) -> str:
        self.count += 1
        return f'{stem}.{self.count}'

    def const(self, array: np.ndarray | float | list, dtype: Any = np.float32) -> str:
        arr = np.asarray(array, dtype=dtype)
        name = self.name('c')
        self.inits.append(numpy_helper.from_array(arr, name))
        return name

    def node(self, op: str, inputs: list[str], **attrs: Any) -> str:
        out = self.name(op)
        self.nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        return out

    def ident(self, t: str) -> str:
        return self.node('Identity', [t]) if self.identities else t

    def weight(self, shape: tuple[int, ...], fan_in: int, gain: float = 1.0) -> str:
        return self.const(self.rng.standard_normal(shape) * gain / np.sqrt(fan_in))

    def bias(self, n: int) -> np.ndarray:
        return self.rng.standard_normal(n).astype(np.float32) * 0.1

    def conv(
        self,
        x: str,
        cout: int,
        cin: int,
        k: tuple[int, int],
        *,
        stride: tuple[int, int] = (1, 1),
        pads: tuple[int, int, int, int] | None = None,
        group: int = 1,
        same_upper: bool = False,
        bias: bool = True,
    ) -> str:
        w = self.weight((cout, cin // group, *k), cin // group * k[0] * k[1], 1.4)
        attrs: dict[str, Any] = {
            'kernel_shape': list(k),
            'strides': list(stride),
            'dilations': [1, 1],
            'group': group,
        }
        if same_upper:
            attrs['auto_pad'] = 'SAME_UPPER'
        else:
            p = pads if pads is not None else (k[0] // 2, k[1] // 2, k[0] // 2, k[1] // 2)
            attrs['pads'] = list(p)
        if bias and not self.add_style:
            return self.node('Conv', [x, w, self.const(self.bias(cout))], **attrs)
        y = self.node('Conv', [x, w], **attrs)
        if not bias:
            return y
        return self.ident(self.node('Add', [y, self.const(self.bias(cout).reshape(1, cout, 1, 1))]))

    def relu(self, x: str) -> str:
        return self.node('Relu', [x])

    def gelu(self, x: str) -> str:
        x = self.ident(x)
        d = self.node('Div', [x, self.const(SQRT2)])
        e = self.node('Erf', [d])
        a = self.node('Add', [e, self.const(1.0)])
        m = self.node('Mul', [x, a])
        return self.node('Mul', [m, self.const(0.5)])

    def swish(self, x: str) -> str:
        return self.node('Mul', [x, self.node('Sigmoid', [x])])

    def hard_sigmoid(self, x: str) -> str:
        return self.node('HardSigmoid', [x], alpha=HARD_ALPHA, beta=0.5)

    def batch_norm(self, x: str, c: int) -> str:
        gamma = self.const(1.0 + 0.1 * self.rng.standard_normal(c))
        beta = self.const(0.1 * self.rng.standard_normal(c))
        mean = self.const(0.1 * self.rng.standard_normal(c))
        var = self.const(1.0 + 0.2 * self.rng.random(c))
        return self.node(
            'BatchNormalization', [x, gamma, beta, mean, var], epsilon=1e-5, momentum=0.9
        )

    def stem_and_blocks(self, x: str, blocks: tuple[Any, ...]) -> str:
        a = self.relu(self.conv(x, STEM[0], 3, (3, 3), stride=(2, 2)))
        b = self.relu(self.conv(a, STEM[1], STEM[0], (2, 2), same_upper=True))
        b = self.relu(self.conv(b, STEM[2], STEM[1], (2, 2), same_upper=True))
        p = self.node(
            'MaxPool', [a], kernel_shape=[2, 2], strides=[1, 1], auto_pad='SAME_UPPER', ceil_mode=0
        )
        cat = self.node('Concat', [self.ident(p), self.ident(b)], axis=1)
        t = self.relu(self.conv(self.ident(cat), STEM[3], STEM[0] + STEM[2], (3, 3), stride=(2, 2)))
        t = self.relu(self.conv(t, PRE, STEM[3], (1, 1), pads=(0, 0, 0, 0)))
        for c_in, hidden, c_out, stride, se, res in blocks:
            t = self.block(t, c_in, hidden, c_out, stride, se, res)
        return t

    def block(
        self, t: str, c_in: int, hidden: int, c_out: int, stride: Any, se: int, res: bool
    ) -> str:
        dw = self.conv(t, c_in, c_in, (3, 3), stride=stride, pads=(1, 1, 1, 1), group=c_in)
        x = dw
        if se:
            m = self.node('ReduceMean', [self.ident(x)], axes=[2, 3], keepdims=1)
            s = self.relu(self.conv(m, se, c_in, (1, 1), pads=(0, 0, 0, 0)))
            s = self.hard_sigmoid(self.conv(s, c_in, se, (1, 1), pads=(0, 0, 0, 0)))
            x = self.node('Mul', [self.ident(x), s])
        x = self.ident(x)
        h = self.gelu(self.conv(x, hidden, c_in, (1, 1), pads=(0, 0, 0, 0)))
        y = self.conv(h, c_out, hidden, (1, 1), pads=(0, 0, 0, 0))
        return self.ident(self.node('Add', [x, y])) if res else y

    def finish(
        self, name: str, opset: int, out: str, shapes: tuple[list[Any], list[Any]]
    ) -> onnx.ModelProto:
        graph = helper.make_graph(
            self.nodes,
            name,
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, shapes[0])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, shapes[1])],
            self.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        return model


# ------------------------------------------------------------------------------------------ detector


def _asf(b: _B, s: str, width: int, mid: int) -> str:
    x = b.conv(s, mid, width, (1, 1), pads=(0, 0, 0, 0))
    for k in (7, 5, 3):
        h = k // 2
        main = b.conv(x, mid, mid, (k, k), pads=(h,) * 4)
        tall = b.conv(x, mid, mid, (k, 1), pads=(h, 0, h, 0))
        wide = b.conv(x, mid, mid, (1, k), pads=(0, h, 0, h))
        x = b.node('Add', [b.node('Add', [main, tall]), wide])
    e = b.relu(b.conv(x, width, mid, (1, 1), pads=(0, 0, 0, 0)))
    return b.node('Add', [s, e])


def tiny_det(seed: int = 11, inner: int = 16, width: int = 8, mid: int = 4) -> onnx.ModelProto:
    b = _B(np.random.default_rng(seed))
    t = 'x'
    outs: list[str] = []
    a = b.relu(b.conv(t, STEM[0], 3, (3, 3), stride=(2, 2)))
    c1 = b.relu(b.conv(a, STEM[1], STEM[0], (2, 2), same_upper=True))
    c2 = b.relu(b.conv(c1, STEM[2], STEM[1], (2, 2), same_upper=True))
    p = b.node(
        'MaxPool', [a], kernel_shape=[2, 2], strides=[1, 1], auto_pad='SAME_UPPER', ceil_mode=0
    )
    cat = b.node('Concat', [p, c2], axis=1)
    t = b.relu(b.conv(cat, STEM[3], STEM[0] + STEM[2], (3, 3), stride=(2, 2)))
    t = b.relu(b.conv(t, PRE, STEM[3], (1, 1), pads=(0, 0, 0, 0)))
    for c_in, hidden, c_out, stride, se, res in DET_BLOCKS:
        t = b.block(t, c_in, hidden, c_out, stride, se, res)
        outs.append(t)
    taps = [outs[i] for i in (0, 2, 4, 6)]
    chans = [DET_BLOCKS[i][2] for i in (0, 2, 4, 6)]
    ins = [
        b.conv(f, inner, c, (1, 1), pads=(0, 0, 0, 0), bias=False)
        for f, c in zip(taps, chans, strict=True)
    ]

    def resize(x: str, factor: int) -> str:
        return b.node(
            'Resize',
            [
                x,
                b.const(np.zeros(0, np.float32)),
                b.const([1.0, 1.0, float(factor), float(factor)]),
            ],
            mode='nearest',
            coordinate_transformation_mode='asymmetric',
            nearest_mode='floor',
        )

    p3 = ins[3]
    p2 = b.node('Add', [ins[2], resize(p3, 2)])
    p1 = b.node('Add', [ins[1], resize(p2, 2)])
    p0 = b.node('Add', [ins[0], resize(p1, 2)])
    q = []
    for pt in (p0, p1, p2, p3):
        dw = b.conv(pt, inner, inner, (9, 9), pads=(4,) * 4, group=inner)
        q.append(b.conv(dw, width, inner, (1, 1), pads=(0, 0, 0, 0)))
    r = [q[0]]
    for i in range(3):
        d = b.conv(r[i], width, width, (3, 3), stride=(2, 2), pads=(1,) * 4, bias=False)
        r.append(b.node('Add', [q[i + 1], d]))
    s = []
    for rt in r:
        dw = b.conv(rt, width, width, (9, 9), pads=(4,) * 4, group=width)
        s.append(b.conv(dw, width, width, (1, 1), pads=(0, 0, 0, 0)))
    a_out = [_asf(b, st, width, mid) for st in s]
    joined = b.node(
        'Concat', [resize(a_out[3], 8), resize(a_out[2], 4), resize(a_out[1], 2), a_out[0]], axis=1
    )
    h = b.relu(b.conv(joined, width, 4 * width, (3, 3), pads=(1,) * 4))
    up1 = b.node(
        'ConvTranspose',
        [h, b.weight((width, width, 2, 2), width * 4)],
        kernel_shape=[2, 2],
        strides=[2, 2],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        group=1,
    )
    h = b.relu(b.node('Add', [up1, b.const(b.bias(width).reshape(1, width, 1, 1))]))
    up2 = b.node(
        'ConvTranspose',
        [h, b.weight((width, 1, 2, 2), width * 4)],
        kernel_shape=[2, 2],
        strides=[2, 2],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        group=1,
    )
    biased = b.node('Add', [up2, b.const(b.bias(1).reshape(1, 1, 1, 1))])
    out = b.name('fetch_name_0')
    b.nodes.append(helper.make_node('Sigmoid', [biased], [out], name=out))
    return b.finish('tiny_det', 14, out, (['N', 3, 'H', 'W'], ['N', 1, 'H', 'W']))


# ----------------------------------------------------------------------------------------- recogniser


def _layer_norm(b: _B, x: str, c: int, eps: float) -> str:
    x = b.ident(x)
    mean = b.node('ReduceMean', [x], axes=[-1])
    sub = b.node('Sub', [x, mean])
    pw = b.node('Pow', [sub, b.const(2.0)])
    var = b.node('ReduceMean', [pw], axes=[-1])
    root = b.node('Sqrt', [b.node('Add', [var, b.const(eps)])])
    div = b.node('Div', [sub, root])
    gain = b.const(1.0 + 0.1 * b.rng.standard_normal(c))
    return b.node('Add', [b.node('Mul', [div, gain]), b.const(0.1 * b.rng.standard_normal(c))])


def _linear(b: _B, x: str, n_in: int, n_out: int) -> str:
    mm = b.node('MatMul', [x, b.weight((n_in, n_out), n_in)])
    return b.ident(b.node('Add', [mm, b.const(b.bias(n_out))]))


def _slice(b: _B, x: str, i: int) -> str:
    sl = b.node(
        'Slice',
        [
            x,
            b.const([i], np.int64),
            b.const([i + 1], np.int64),
            b.const([0], np.int64),
            b.const([1], np.int64),
        ],
    )
    return b.ident(b.node('Squeeze', [sl], axes=[0]))


def _block_tokens(b: _B, x: str, c: int, heads: int, hidden: int, eps: tuple[float, float]) -> str:
    dh = c // heads
    ln = _layer_norm(b, x, c, eps[0])
    qkv = _linear(b, ln, c, 3 * c)
    rs = b.node('Reshape', [qkv, b.const([0, -1, 3, heads, dh], np.int64)])
    st = b.node('Transpose', [rs], perm=[2, 0, 3, 1, 4])
    q, k, v = (_slice(b, st, i) for i in range(3))
    scaled = b.node('Mul', [q, b.const([dh**-0.5])])
    q2 = b.node('Reshape', [scaled, b.node('Shape', [q])])
    kt = b.node('Transpose', [k], perm=[0, 1, 3, 2])
    sm = b.node('Softmax', [b.node('MatMul', [q2, kt])], axis=3)
    ctx = b.node('Transpose', [b.node('MatMul', [sm, v])], perm=[0, 2, 1, 3])
    flat = b.node('Reshape', [ctx, b.const([0, -1, c], np.int64)])
    x = b.ident(b.node('Add', [x, _linear(b, flat, c, c)]))
    ln = _layer_norm(b, x, c, eps[1])
    h = b.swish(_linear(b, ln, c, hidden))
    return b.ident(b.node('Add', [x, _linear(b, h, hidden, c)]))


def tiny_rec(
    seed: int = 12, width: int = 16, heads: int = 2, layers: int = 2, classes: int = 10
) -> onnx.ModelProto:
    b = _B(np.random.default_rng(seed), add_style=True, identities=True)
    t = b.stem_and_blocks('x', REC_BLOCKS)
    c_last = REC_BLOCKS[-1][2]
    pooled = b.node(
        'AveragePool',
        [b.ident(t)],
        kernel_shape=[3, 2],
        strides=[3, 2],
        pads=[0, 0, 0, 0],
        ceil_mode=0,
        count_include_pad=0,
    )
    s0 = b.swish(
        b.batch_norm(b.conv(pooled, width, c_last, (1, 1), pads=(0, 0, 0, 0), bias=False), width)
    )
    s1 = b.swish(
        b.batch_norm(b.conv(pooled, width, c_last, (1, 1), pads=(0, 0, 0, 0), bias=False), width)
    )
    s2 = b.swish(
        b.batch_norm(
            b.conv(s1, width, width, (1, 7), pads=(0, 3, 0, 3), group=width, bias=False), width
        )
    )
    feat = b.ident(b.node('Add', [s1, s2]))
    shape = b.node('Shape', [feat])
    head2 = b.node('Slice', [shape, b.const([0], np.int64), b.const([2], np.int64)])
    flat_shape = b.node('Concat', [head2, b.const([-1], np.int64)], axis=0)
    x = b.node('Transpose', [b.node('Reshape', [feat, flat_shape])], perm=[0, 2, 1])
    eps = [(1e-5, 1e-5)] * layers
    for layer in range(layers):
        x = _block_tokens(b, x, width, heads, 2 * width, eps[layer])
    norm = _layer_norm(b, x, width, 1e-6)
    step = b.node(
        'Slice', [b.node('Shape', [norm]), b.const([1], np.int64), b.const([2], np.int64)]
    )
    back_shape = b.node(
        'Concat',
        [b.const([0], np.int64), b.const([1], np.int64), step, b.const([-1], np.int64)],
        axis=0,
    )
    back = b.node('Transpose', [b.node('Reshape', [norm, back_shape])], perm=[0, 3, 1, 2])
    y = b.ident(b.node('Add', [back, s0]))
    seq = b.node('Transpose', [b.node('Squeeze', [y], axes=[2])], perm=[0, 2, 1])
    logits = _linear(b, seq, width, classes)
    out = b.name('fetch_name_0')
    b.nodes.append(helper.make_node('Softmax', [logits], [out], name=out, axis=2))
    return b.finish('tiny_rec', 11, out, (['N', 3, 48, 'W'], ['N', 'T', classes]))
