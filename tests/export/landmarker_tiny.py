"""Tiny synthetic stand-ins for the two models of the MediaPipe Face Landmarker bundle: random float16 weights,
never the real checkpoint, built through LiteRT's own TFLite schema object API (``ModelT.Pack``) with the
operators, options, ``DEQUANTIZE`` folding and input and output tensor names of the published members, so
``weights.face_landmarker`` reads them exactly as it reads the real files. Only the sizes are small.

Landmarker: a 16 x 16 input, a stride-2 stem, a residual depthwise block with PReLU, a max pool with channel
padding, and three heads (1434 landmark values, the presence logit, the tongue score through a logistic and a
reshape). Blendshapes: the 146-point input normalised as the real model does, a token mixer and a channel mixer
with layer norms written as MEAN, SQUARED_DIFFERENCE and RSQRT, a class token and the 52 scores.

``python tests/export/landmarker_tiny.py`` records the LiteRT outputs on the committed inputs into
``landmarker_tiny_recorded.json``; the tests compare the converter's NumPy forward with that record.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s


RECORDED = Path(__file__).resolve().parent / 'landmarker_tiny_recorded.json'
LANDMARKER = 'face_landmarks_detector.tflite'
BLENDSHAPES = 'face_blendshapes.tflite'
SIDE = 16

_OPTIONS = {
    'CONV_2D': ('Conv2DOptions', s.Conv2DOptionsT),
    'DEPTHWISE_CONV_2D': ('DepthwiseConv2DOptions', s.DepthwiseConv2DOptionsT),
    'MAX_POOL_2D': ('Pool2DOptions', s.Pool2DOptionsT),
    'ADD': ('AddOptions', s.AddOptionsT),
    'SUB': ('SubOptions', s.SubOptionsT),
    'MUL': ('MulOptions', s.MulOptionsT),
    'DIV': ('DivOptions', s.DivOptionsT),
    'CONCATENATION': ('ConcatenationOptions', s.ConcatenationOptionsT),
    'MEAN': ('ReducerOptions', s.ReducerOptionsT),
    'SUM': ('ReducerOptions', s.ReducerOptionsT),
    'RESHAPE': ('ReshapeOptions', s.ReshapeOptionsT),
    'TRANSPOSE': ('TransposeOptions', s.TransposeOptionsT),
    'PAD': ('PadOptions', s.PadOptionsT),
    'STRIDED_SLICE': ('StridedSliceOptions', s.StridedSliceOptionsT),
    'SQUARED_DIFFERENCE': ('SquaredDifferenceOptions', s.SquaredDifferenceOptionsT),
    'NEG': ('NegOptions', s.NegOptionsT),
    'DEQUANTIZE': ('DequantizeOptions', s.DequantizeOptionsT),
}


@dataclass
class Graph:
    """A one-subgraph TFLite model under construction."""

    rng: np.random.Generator
    tensors: list[Any] = field(default_factory=list)
    buffers: list[Any] = field(default_factory=lambda: [s.BufferT()])
    operators: list[Any] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    float16: dict[int, np.ndarray] = field(
        default_factory=dict
    )  # DEQUANTIZE output -> source values

    def tensor(self, shape: list[int], kind: int, name: str = '', data: bytes | None = None) -> int:
        t = s.TensorT()
        t.shape = np.asarray(shape, dtype=np.int32)
        t.type = kind
        t.name = name or f't{len(self.tensors)}'
        t.buffer = 0
        if data is not None:
            b = s.BufferT()
            b.data = np.frombuffer(data, dtype=np.uint8)
            self.buffers.append(b)
            t.buffer = len(self.buffers) - 1
        self.tensors.append(t)
        return len(self.tensors) - 1

    def act(self, shape: list[int], name: str = '') -> int:
        return self.tensor(shape, s.TensorType.FLOAT32, name)

    def ints(self, values: list[int] | list[list[int]] | int) -> int:
        a = np.asarray(values, dtype='<i4')
        return self.tensor(list(a.shape), s.TensorType.INT32, data=a.tobytes())

    def half(self, shape: list[int], scale: float = 0.3) -> int:
        """A float16 constant and the DEQUANTIZE that widens it (as the published float16 members are)."""
        values = (self.rng.standard_normal(shape) * scale).astype('<f2')
        src = self.tensor(shape, s.TensorType.FLOAT16, data=values.tobytes())
        dst = self.act(shape)
        self.op('DEQUANTIZE', [src], [dst])
        self.float16[dst] = values.astype(np.float32)
        return dst

    def op(self, name: str, inputs: list[int], outputs: list[int], **options: Any) -> int:
        if name not in self.codes:
            self.codes.append(name)
        o = s.OperatorT()
        o.opcodeIndex = self.codes.index(name)
        o.inputs = np.asarray(inputs, dtype=np.int32)
        o.outputs = np.asarray(outputs, dtype=np.int32)
        if name in _OPTIONS:
            union, cls = _OPTIONS[name]
            o.builtinOptionsType = getattr(s.BuiltinOptions, union)
            o.builtinOptions = cls()
            for key, value in options.items():
                setattr(o.builtinOptions, key, value)
        self.operators.append(o)
        return outputs[0]

    def build(self, inputs: list[int], outputs: list[int]) -> bytes:
        model = s.ModelT()
        model.version = 3
        model.description = 'tiny stand-in'
        codes = []
        for name in self.codes:
            c = s.OperatorCodeT()
            c.builtinCode = getattr(s.BuiltinOperator, name)
            c.deprecatedBuiltinCode = min(c.builtinCode, 127)
            c.version = 1
            codes.append(c)
        model.operatorCodes = codes
        graph = s.SubGraphT()
        graph.tensors = self.tensors
        graph.inputs = np.asarray(inputs, dtype=np.int32)
        graph.outputs = np.asarray(outputs, dtype=np.int32)
        graph.operators = self.operators
        graph.name = 'main'
        model.subgraphs = [graph]
        model.buffers = self.buffers
        builder = flatbuffers.Builder(1024)
        builder.Finish(model.Pack(builder), file_identifier=b'TFL3')
        return bytes(builder.Output())


def _conv(g: Graph, x: int, shape: list[int], out_c: int, k: int, **opts: Any) -> int:
    n, h, w, c = shape
    stride = opts.pop('stride', 1)
    padding = opts.pop('padding', s.Padding.SAME)
    oh = -(-h // stride) if padding == s.Padding.SAME else (h - k) // stride + 1
    ow = -(-w // stride) if padding == s.Padding.SAME else (w - k) // stride + 1
    y = g.act([n, oh, ow, out_c], opts.pop('name', ''))
    g.op(
        'CONV_2D',
        [x, g.half([out_c, k, k, c]), g.half([out_c], 0.1)],
        [y],
        padding=padding,
        strideH=stride,
        strideW=stride,
        **opts,
    )
    return y


def landmarker(
    seed: int = 1, extra_op: str | None = None, output_names: tuple[str, ...] | None = None
) -> bytes:
    """The FaceMesh V2 stand-in; ``extra_op`` adds one more operator of that builtin name (an unknown one)."""
    g = Graph(np.random.default_rng(seed))
    x = g.act([1, SIDE, SIDE, 3], 'input_12')
    h = _conv(g, x, [1, SIDE, SIDE, 3], 8, 3, stride=2)
    side = SIDE // 2
    p = g.act([1, side, side, 8])
    g.op('PRELU', [h, g.half([1, 1, 8])], [p])
    d = g.act([1, side, side, 8])
    g.op(
        'DEPTHWISE_CONV_2D',
        [p, g.half([1, 3, 3, 8]), g.half([8], 0.1)],
        [d],
        padding=s.Padding.SAME,
        strideH=1,
        strideW=1,
        depthMultiplier=1,
    )
    pw = _conv(g, d, [1, side, side, 8], 8, 1)
    r = g.act([1, side, side, 8])
    g.op('ADD', [p, pw], [r])
    r2 = g.act([1, side, side, 8])
    g.op('PRELU', [r, g.half([1, 1, 8])], [r2])
    side //= 2
    pool = g.act([1, side, side, 8])
    g.op(
        'MAX_POOL_2D',
        [r2],
        [pool],
        padding=s.Padding.VALID,
        strideH=2,
        strideW=2,
        filterHeight=2,
        filterWidth=2,
    )
    padded = g.act([1, side, side, 16])
    g.op('PAD', [pool, g.ints([[0, 0], [0, 0], [0, 0], [0, 8]])], [padded])
    wide = _conv(g, pool, [1, side, side, 8], 16, 1)
    trunk = g.act([1, side, side, 16])
    g.op('ADD', [padded, wide], [trunk])
    if extra_op is not None:
        extra = g.act([1, side, side, 16])
        g.op(extra_op, [trunk], [extra])
        trunk = extra
    names = output_names or ('Identity', 'Identity_1', 'Identity_2')
    shape = [1, side, side, 16]
    landmarks = _conv(g, trunk, shape, 1434, side, padding=s.Padding.VALID, name=names[0])
    presence = _conv(g, trunk, shape, 1, side, padding=s.Padding.VALID, name=names[1])
    logit = _conv(g, trunk, shape, 1, side, padding=s.Padding.VALID)
    prob = g.act([1, 1, 1, 1])
    g.op('LOGISTIC', [logit], [prob])
    tongue = g.act([1, 1], names[2])
    g.op('RESHAPE', [prob, g.ints([-1, 1])], [tongue])
    return g.build([x], [landmarks, presence, tongue])


def _layer_norm(g: Graph, x: int, shape: list[int]) -> int:
    c = shape[-1]
    reduced = [*shape[:-1], 1]
    axes = g.ints([3])
    mean = g.act(reduced)
    g.op('MEAN', [x, axes], [mean], keepDims=True)
    neg = g.act(reduced)
    g.op('NEG', [mean], [neg])
    sq = g.act(shape)
    g.op('SQUARED_DIFFERENCE', [x, mean], [sq])
    var = g.act(reduced)
    g.op('MEAN', [sq, axes], [var], keepDims=True)
    eps = g.act(reduced)
    g.op('ADD', [var, _eps(g)], [eps])
    inv = g.act(reduced)
    g.op('RSQRT', [eps], [inv])
    scale = g.act(shape)
    g.op('MUL', [inv, g.half([c], 0.5)], [scale])
    a = g.act(shape)
    g.op('MUL', [x, scale], [a])
    b = g.act(shape)
    g.op('MUL', [neg, scale], [b])
    out = g.act(shape)
    g.op('ADD', [a, b], [out])
    return out


def _eps(g: Graph) -> int:
    value = np.asarray(1e-3, dtype='<f4')
    return g.tensor([], s.TensorType.FLOAT32, data=value.tobytes())


def blendshapes(
    seed: int = 2, scores: int = 52, output_name: str = 'StatefulPartitionedCall:0'
) -> bytes:
    """The Blendshape V2 stand-in: 146 points in, ``scores`` values out."""
    g = Graph(np.random.default_rng(seed))
    x = g.act([1, 146, 2], 'serving_default_input_points:0')
    centre = g.act([1, 1, 2])
    g.op('MEAN', [x, g.ints(-2)], [centre], keepDims=True)
    shifted = g.act([1, 146, 2])
    g.op('SUB', [x, centre], [shifted])
    sq = g.act([1, 146, 2])
    g.op('MUL', [shifted, shifted], [sq])
    dist2 = g.act([1, 146, 1])
    g.op('SUM', [sq, g.ints([-1])], [dist2], keepDims=True)
    dist = g.act([1, 146, 1])
    g.op('SQRT', [dist2], [dist])
    spread = g.act([1, 1, 1])
    g.op('MEAN', [dist, g.ints(-2)], [spread], keepDims=True)
    unit = g.act([1, 146, 2])
    g.op('DIV', [shifted, spread], [unit])
    four = g.act([1, 1, 146, 2])
    g.op('RESHAPE', [unit, g.ints([1, 1, 146, 2])], [four])
    whole = g.act([1, 1, 146, 2])
    g.op(
        'STRIDED_SLICE',
        [four, g.ints([0, 0, 0, 0]), g.ints([0, 1, 146, 2]), g.ints([1, 1, 1, 1])],
        [whole],
        beginMask=15,
        endMask=15,
    )
    scaled = g.act([1, 1, 146, 2])
    g.op('MUL', [whole, g.half([])], [scaled])
    t = g.act([1, 1, 2, 146])
    perm = g.ints([0, 1, 3, 2])
    g.op('TRANSPOSE', [scaled, perm], [t])
    mixed = _conv(g, t, [1, 1, 2, 146], 6, 1)
    back = g.act([1, 1, 6, 2])
    g.op('TRANSPOSE', [mixed, perm], [back])
    tokens = _conv(g, back, [1, 1, 6, 2], 8, 1)
    seq = g.act([1, 1, 7, 8])
    g.op('CONCATENATION', [g.half([1, 1, 1, 8]), tokens], [seq], axis=-2)
    normed = _layer_norm(g, seq, [1, 1, 7, 8])
    hidden = _conv(g, normed, [1, 1, 7, 8], 16, 1, fusedActivationFunction=1)
    out = _conv(g, hidden, [1, 1, 7, 16], 8, 1)
    res = g.act([1, 1, 7, 8])
    g.op('ADD', [out, seq], [res])
    first2 = g.act([1, 1, 2, 8])
    g.op(
        'STRIDED_SLICE',
        [res, g.ints([0, 0, 0, 0]), g.ints([0, 0, 2, 0]), g.ints([1, 1, 1, 1])],
        [first2],
        beginMask=15,
        endMask=11,
    )
    token = g.act([1, 1, 1, 8])
    g.op(
        'STRIDED_SLICE',
        [first2, g.ints([0, 0, 0, 0]), g.ints([0, 0, 1, 0]), g.ints([1, 1, 1, 1])],
        [token],
        beginMask=11,
        endMask=11,
    )
    head = _conv(g, token, [1, 1, 1, 8], scores, 1)
    prob = g.act([1, 1, 1, scores])
    g.op('LOGISTIC', [head], [prob])
    flat = g.act([1, scores])
    g.op('RESHAPE', [prob, g.ints([1, scores])], [flat])
    y = g.act([scores], output_name)
    g.op(
        'STRIDED_SLICE',
        [flat, g.ints([0, 0]), g.ints([1, scores]), g.ints([1, 1])],
        [y],
        beginMask=2,
        endMask=2,
        shrinkAxisMask=1,
    )
    return g.build([x], [y])


def bundle(members: dict[str, bytes] | None = None) -> bytes:
    """A ``face_landmarker.task``-shaped zip of the two stand-ins (stored, as the real bundle is)."""
    members = members or {LANDMARKER: landmarker(), BLENDSHAPES: blendshapes()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for name, data in members.items():
            z.writestr(zipfile.ZipInfo(name, date_time=(2023, 5, 3, 0, 0, 0)), data)
    return buf.getvalue()


def inputs() -> dict[str, np.ndarray]:
    """The committed inputs: RGB 0-255 for the landmarker, 146 points for the blendshape model."""
    record = json.loads(RECORDED.read_text(encoding='utf-8'))
    return {
        'landmarker': np.asarray(record['landmarker']['input'], dtype=np.float32),
        'blendshapes': np.asarray(record['blendshapes']['input'], dtype=np.float32),
    }


def _record() -> None:
    """Write the inputs and LiteRT's outputs on them (run once, when the stand-ins change)."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (1, SIDE, SIDE, 3)).astype(np.float32)
    points = np.round(rng.uniform(40.0, 220.0, (1, 146, 2)), 2).astype(np.float32)
    out: dict[str, Any] = {}
    for key, model, x, feed in (
        ('landmarker', landmarker(), image, image / np.float32(255.0)),
        ('blendshapes', blendshapes(), points, points),
    ):
        it = Interpreter(
            model_content=model,
            num_threads=1,
            experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        it.allocate_tensors()
        it.set_tensor(it.get_input_details()[0]['index'], feed.astype(np.float32))
        it.invoke()
        outputs = {d['name']: it.get_tensor(d['index']).tolist() for d in it.get_output_details()}
        out[key] = {'input': x.tolist(), 'outputs': outputs}
    RECORDED.write_text(json.dumps(out, indent=None) + '\n', encoding='utf-8')


if __name__ == '__main__':
    _record()
    sys.exit(0)
