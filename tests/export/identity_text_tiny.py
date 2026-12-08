"""A tiny synthetic stand-in for the identity text reader's ONNX graph: random weights, never a real
checkpoint, built with the node names, operator order and layouts of the Keras export of
``cct-s-v2-global-model`` so that ``weights.identity_text`` reads it exactly as it reads the real file.

Only the structure is the real model's (stem with max-blur pool, one-hot patch unfolding and dense,
position embedding, pre-norm blocks with dynamic tanh, token reducer, post-reduce blocks, per-slot dense
and softmax); the sizes are small: 16 x 32 input, stems of 4, 6, 8 and 8 channels, tokens of 24 channels
in 2 heads of 12, a reducer of 4 heads of 6, 4 slots over an alphabet of 8 characters. Heads of 12 and 6
are not multiples of 32, which is what the device attention kernel's lane layout has to get right.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


PREFIX = 'CCT_OCR_1/'
ALPHABET = '0123ABC_'
PAD = '_'
HEAD_GAIN = 14.0
STEM_GAIN = 5.0


@dataclass(frozen=True)
class TinyConfig:
    height: int = 16
    width: int = 32
    stem: tuple[int, ...] = (4, 6, 8, 8)
    dim: int = 24
    heads: int = 2
    layers: int = 2
    post_layers: int = 1
    reducer_heads: int = 4
    slots: int = 4
    seed: int = 3

    @property
    def grid(self) -> tuple[int, int]:
        return self.height // 4, self.width // 4

    @property
    def tokens(self) -> int:
        return self.grid[0] * self.grid[1]


@dataclass
class _Builder:
    cfg: TinyConfig
    rng: np.random.Generator
    nodes: list[Any] = field(default_factory=list)
    inits: list[Any] = field(default_factory=list)
    adds: int = 0

    def const(self, name: str, array: np.ndarray | np.generic) -> str:
        full = PREFIX + name
        self.inits.append(numpy_helper.from_array(np.asarray(array), full))
        return full

    def rand(self, name: str, *shape: int, scale: float = 0.3, shift: float = 0.0) -> str:
        data = shift + scale * self.rng.standard_normal(shape)
        return self.const(name, data.astype(np.float32))

    def node(self, op: str, name: str, inputs: list[str], **attrs: Any) -> str:
        out = f'{PREFIX}{name}:0'
        self.nodes.append(helper.make_node(op, inputs, [out], name=PREFIX + name, **attrs))
        return out

    def dyt(self, prefix: str, tag: str, x: str, dim: int) -> str:
        alpha = self.const(
            f'{prefix}/dy_t_{tag}/Mul/ReadVariableOp:0', np.float32(0.5 + self.rng.random())
        )
        gamma = self.rand(f'{prefix}/dy_t_{tag}/mul_1/ReadVariableOp:0', dim, scale=0.2, shift=1.0)
        beta = self.rand(f'{prefix}/dy_t_{tag}/add/ReadVariableOp:0', dim, scale=0.2)
        m = self.node('Mul', f'{prefix}/dy_t_{tag}/Mul', [alpha, x])
        t = self.node('Tanh', f'{prefix}/dy_t_{tag}/Tanh', [m])
        g = self.node('Mul', f'{prefix}/dy_t_{tag}/mul_1', [t, gamma])
        return self.node('Add', f'{prefix}/dy_t_{tag}/add', [g, beta])

    def dense(
        self, prefix: str, x: str, inp: int, out: int, *, silu: bool = False, gain: float = 1.0
    ) -> str:
        w = self.rand(f'{prefix}/Cast/ReadVariableOp:0', inp, out, scale=gain * inp**-0.5)
        b = self.rand(f'{prefix}/BiasAdd/ReadVariableOp:0', out, scale=0.1)
        y = self.node(
            'Add', f'{prefix}/BiasAdd', [self.node('MatMul', f'{prefix}/MatMul', [x, w]), b]
        )
        if not silu:
            return y
        s = self.node('Sigmoid', f'{prefix}/Sigmoid', [y])
        return self.node('Mul', f'{prefix}/mul_1', [y, s])

    def conv_silu(self, name: str, x: str, cin: int, cout: int) -> str:
        w = self.rand(
            f'{name}/convolution/ReadVariableOp:0', cout, cin, 3, 3, scale=(9 * cin) ** -0.5 * 1.5
        )
        b = self.rand(f'{name}/Squeeze:0', cout, scale=0.1)
        y = self.node(
            'Conv', f'{name}/BiasAdd', [x, w, b],
            kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1,
        )  # fmt: skip
        s = self.node('Sigmoid', f'{name}/Sigmoid', [y])
        return self.node('Mul', f'{name}/mul_1', [y, s])

    def attention(
        self, prefix: str, mha: str, xq: str, xkv: str, dim: int, heads: int, lens: tuple[int, int]
    ) -> str:
        """Multi-head attention as the Keras export lays it out; ``lens`` is (query, key) tokens."""
        hd = dim // heads
        p = f'{prefix}/{mha}'
        proj: dict[str, str] = {}
        for which, src, length in (
            ('value', xkv, lens[1]),
            ('query', xq, lens[0]),
            ('key', xkv, lens[1]),
        ):
            w = self.rand(f'{p}/{which}_1/Reshape:0', dim, dim, scale=dim**-0.5)
            b = self.rand(f'{p}/{which}_1/Add/ReadVariableOp:0', heads, hd, scale=0.1)
            shape = self.const(
                f'{p}/{which}_1/shape', np.array([-1, length, heads, hd], dtype=np.int64)
            )
            m = self.node('MatMul', f'{p}/{which}_1/MatMul', [src, w])
            r = self.node('Reshape', f'{p}/{which}_1/Reshape_1', [m, shape])
            proj[which] = self.node('Add', f'{p}/{which}_1/Add', [r, b])
        scale = self.const(f'{p}/Cast/x:0', np.float32(hd**-0.5))
        v = self.node('Transpose', f'{p}/transpose_3', [proj['value']], perm=[0, 2, 1, 3])
        q = self.node('Mul', f'{p}/Mul', [proj['query'], scale])
        k = self.node('Transpose', f'{p}/transpose', [proj['key']], perm=[0, 2, 1, 3])
        qt = self.node('Transpose', f'{p}/transpose_1', [q], perm=[0, 2, 3, 1])
        scores = self.node('MatMul', f'{p}/MatMul', [k, qt])
        sm = self.node('Softmax', f'{p}/softmax_1/Softmax', [scores], axis=2)
        smt = self.node('Transpose', f'{p}/transpose_2', [sm], perm=[0, 1, 3, 2])
        ctx = self.node('MatMul', f'{p}/MatMul_1', [smt, v])
        ctxt = self.node('Transpose', f'{p}/transpose_4', [ctx], perm=[0, 2, 1, 3])
        shape = self.const(
            f'{p}/attention_output_1/shape', np.array([-1, lens[0], dim], dtype=np.int64)
        )
        flat = self.node('Reshape', f'{p}/attention_output_1/Reshape', [ctxt, shape])
        w = self.rand(f'{p}/attention_output_1/Reshape_1:0', dim, dim, scale=dim**-0.5)
        b = self.rand(f'{p}/attention_output_1/BiasAdd/ReadVariableOp:0', dim, scale=0.1)
        return self.node(
            'Add',
            f'{p}/attention_output_1/BiasAdd',
            [self.node('MatMul', f'{p}/attention_output_1/MatMul', [flat, w]), b],
        )

    def residual(self, prefix: str, a: str, b: str) -> str:
        self.adds += 1
        return self.node('Add', f'{prefix}/add_{self.adds + 17}_1/Add', [a, b])

    def block(self, prefix: str, mha: str, x: str, tokens: int, tag: int) -> str:
        cfg = self.cfg
        n = self.dyt(prefix, f'{tag}_1', x, cfg.dim)
        a = self.attention(prefix, mha, n, n, cfg.dim, cfg.heads, (tokens, tokens))
        x = self.residual(prefix, x, a)
        n = self.dyt(prefix, f'{tag + 1}_1', x, cfg.dim)
        h = self.dense(
            f'{prefix}/mlp_{tag}_1/dense_{2 * tag - 1}_1', n, cfg.dim, cfg.dim, silu=True
        )
        h = self.dense(f'{prefix}/mlp_{tag}_1/dense_{2 * tag}_1', h, cfg.dim, cfg.dim, silu=True)
        return self.residual(prefix, x, h)


def build(cfg: TinyConfig = TinyConfig()) -> onnx.ModelProto:
    """The tiny reader graph: ``input`` uint8 ``[N, H, W, 3]``, outputs ``plate`` ``[N, slots, classes]``."""
    b = _Builder(cfg, np.random.default_rng(cfg.seed))
    x = b.node('Cast', 'Cast', ['input'], to=TensorProto.FLOAT)
    x = b.node('Mul', 'rescaling_1/mul', [x, b.const('rescaling_1/Cast/x:0', np.float32(1 / 255))])
    x = b.node('Transpose', 'conv_stem_1/conv2d_1/BiasAdd__366', [x], perm=[0, 3, 1, 2])
    chans = [3, *cfg.stem]
    names = ['conv2d_1', 'conv2d_1_2', 'conv2d_2_1', 'conv2d_3_1']
    for i, name in enumerate(names):
        x = b.conv_silu(f'conv_stem_1/{name}', x, chans[i], chans[i + 1])
        if i == 0:
            x = b.node(
                'MaxPool', 'conv_stem_1/max_blur_pooling2d_1/MaxPool2d', [x],
                kernel_shape=[2, 2], strides=[1, 1], pads=[0, 0, 1, 1],
            )  # fmt: skip
            tap = np.array([1.0, 2.0, 1.0], dtype=np.float32)
            blur = np.tile(np.outer(tap, tap)[None, None] / 16.0, (cfg.stem[0], 1, 1, 1)).astype(
                np.float32
            )
            x = b.node(
                'Conv', 'conv_stem_1/max_blur_pooling2d_1/depthwise', [x, b.const('const_fold_opt__584', blur)],
                kernel_shape=[3, 3], strides=[2, 2], pads=[0, 0, 1, 1], dilations=[1, 1], group=cfg.stem[0],
            )  # fmt: skip
    c = cfg.stem[-1]
    onehot = np.zeros((4 * c, c, 2, 2), dtype=np.float32)
    for ky in range(2):
        for kx in range(2):
            for ch in range(c):
                onehot[(ky * 2 + kx) * c + ch, ch, ky, kx] = 1.0
    x = b.node(
        'Conv', 'patch_extractor_1/convolution', [x, b.const('patch_extractor_1/convolution__395:0', onehot)],
        kernel_shape=[2, 2], strides=[2, 2], dilations=[1, 1], group=1, pads=[0, 0, 0, 0],
    )  # fmt: skip
    x = b.node('Transpose', 'patch_extractor_1/convolution__396', [x], perm=[0, 2, 3, 1])
    shape = b.const('patch_extractor_1/shape', np.array([-1, cfg.tokens, 4 * c], dtype=np.int64))
    x = b.node('Reshape', 'patch_extractor_1/Reshape_1', [x, shape])
    x = b.dense('mlp_1/dense_1', x, 4 * c, cfg.dim, silu=True)
    pos = b.rand('pos_emb_1/Slice:0', cfg.tokens, cfg.dim, scale=0.1)
    x = b.node('Add', 'Add', [x, pos])
    for i in range(cfg.layers):
        x = b.block(
            f'transformer_block_{i + 1}_1',
            f'multi_head_attention_{i + 1}_1',
            x,
            cfg.tokens,
            2 * i + 1,
        )
    query = b.rand('token_reducer_1/Tile/ReadVariableOp:0', 1, cfg.slots, cfg.dim, scale=0.6)
    a = b.attention(
        'token_reducer_1', 'mha', query, x, cfg.dim, cfg.reducer_heads, (cfg.slots, cfg.tokens)
    )
    r = b.node('Add', 'token_reducer_1/add', [a, query])
    x = b.dyt('token_reducer_1', '10_1', r, cfg.dim)
    for i in range(cfg.post_layers):
        x = b.block(f'post_reduce_transformer_block_{i + 1}_1', 'mha', x, cfg.slots, 2 * i + 11)
    # A sharp head: reads that differ by slot and crop, so a wrong class shows.
    y = b.dense('plate_1/dense_20_1', x, cfg.dim, len(ALPHABET), gain=HEAD_GAIN)
    out = PREFIX + 'plate_1/dense_20_1/Softmax:0'
    b.nodes.append(
        helper.make_node(
            'Softmax', [y], ['plate'], name=PREFIX + 'plate_1/dense_20_1/Softmax', axis=-1
        )
    )
    del out
    graph = helper.make_graph(
        b.nodes,
        'tiny_cct',
        [
            helper.make_tensor_value_info(
                'input', TensorProto.UINT8, ['N', cfg.height, cfg.width, 3]
            )
        ],
        [
            helper.make_tensor_value_info(
                'plate', TensorProto.FLOAT, ['N', cfg.slots, len(ALPHABET)]
            )
        ],
        b.inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 15)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model
