#!/usr/bin/env python3
"""Write the synthetic fixtures of the face-landmarker tests (plan 17 card CQ2): a tiny FaceMesh V2 and a tiny
Blendshape V2, each converted by ``export/weights/face_landmarker.py`` and verified against the LiteRT interpreter,
and LiteRT's outputs on a few inputs.

    .venv/bin/python engine/crates/faces_rs/tests/fixtures/make_mesh_fixtures.py

The models are random-weight graphs with the operators, options and tensor names of the published members
(built through LiteRT's own schema object API, as ``tests/export/landmarker_tiny.py`` does): the landmarker reads
16 x 16 pixels, has a ``SAME`` stride-2 stem (padded at the end only, the case the engine turns the crop for),
plain and widening blocks (2 x 2 convolution, pool, channel pad) and three 2 x 2 heads; the blendshape model has
the real 146-point input, the real normalisation and four-layer-norm mixer blocks with token mixing between two
transposes, on 17 tokens of 8 channels. The layer-norm epsilon and the input factor are the published model's.
``golden.safetensors`` holds the inputs and LiteRT's outputs on the source graph.

The folders are regenerated, not edited: the Rust tests refuse a changed file by its digest.
"""

# ruff: noqa: E402
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (ROOT / 'export', ROOT, ROOT / 'tests' / 'export'):
    sys.path.insert(0, str(_dir))

import landmarker_tiny as lt
from ai_edge_litert import schema_py_generated as s
from weights import face_landmarker as fl


SIDE = 16
TOKEN_ROWS = 16  # the embedding's tokens; the model's own is 96
CHANNELS = 8  # the model's own is 64
HIDDEN_TOKENS = 24
HIDDEN_CHANNELS = 16
BLOCKS = 2  # the model's own is 4
EPS = 1.0132789611816406e-06  # the published model's layer-norm epsilon (a float16 constant)


def _dw(g: lt.Graph, x: int, side: int, c: int) -> int:
    y = g.act([1, side, side, c])
    g.op(
        'DEPTHWISE_CONV_2D',
        [x, g.half([1, 3, 3, c]), g.half([c], 0.1)],
        [y],
        padding=s.Padding.SAME,
        strideH=1,
        strideW=1,
        depthMultiplier=1,
    )
    return y


def _prelu(g: lt.Graph, x: int, side: int, c: int) -> int:
    y = g.act([1, side, side, c])
    g.op('PRELU', [x, g.half([1, 1, c])], [y])
    return y


def _add(g: lt.Graph, a: int, b: int, shape: list[int]) -> int:
    y = g.act(shape)
    g.op('ADD', [a, b], [y])
    return y


def _pool(g: lt.Graph, x: int, side: int, c: int) -> int:
    y = g.act([1, side // 2, side // 2, c])
    g.op(
        'MAX_POOL_2D',
        [x],
        [y],
        padding=s.Padding.VALID,
        strideH=2,
        strideW=2,
        filterHeight=2,
        filterWidth=2,
    )
    return y


def landmarker() -> bytes:
    g = lt.Graph(np.random.default_rng(11))
    x = g.act([1, SIDE, SIDE, 3], 'input_12')
    side = SIDE // 2
    stem = lt._conv(g, x, [1, SIDE, SIDE, 3], 8, 3, stride=2)
    p = _prelu(g, stem, side, 8)
    inner = _prelu(g, lt._conv(g, p, [1, side, side, 8], 8, 1), side, 8)
    p2 = _prelu(
        g,
        _add(
            g, p, lt._conv(g, _dw(g, inner, side, 8), [1, side, side, 8], 8, 1), [1, side, side, 8]
        ),
        side,
        8,
    )
    # a block that widens: 2 x 2 convolution at stride 2 beside a pool padded with zero channels
    valid = s.Padding.VALID
    down = lt._conv(g, p2, [1, side, side, 8], 8, 2, stride=2, padding=valid)
    pooled = _pool(g, p2, side, 8)
    side //= 2
    padded = g.act([1, side, side, 16])
    g.op('PAD', [pooled, g.ints([[0, 0], [0, 0], [0, 0], [0, 8]])], [padded])
    mid = _dw(g, _prelu(g, down, side, 8), side, 8)
    wide = lt._conv(g, mid, [1, side, side, 8], 16, 1)
    t1 = _prelu(g, _add(g, padded, wide, [1, side, side, 16]), side, 16)
    # a block that narrows its convolution: the pooled map is the shortcut as it is
    down2 = lt._conv(g, t1, [1, side, side, 16], 8, 2, stride=2, padding=valid)
    pooled2 = _pool(g, t1, side, 16)
    side //= 2
    mid2 = _dw(g, _prelu(g, down2, side, 8), side, 8)
    wide2 = lt._conv(g, mid2, [1, side, side, 8], 16, 1)
    trunk = _prelu(g, _add(g, pooled2, wide2, [1, side, side, 16]), side, 16)
    shape = [1, side, side, 16]
    landmarks = lt._conv(g, trunk, shape, 1434, side, padding=valid, name='Identity')
    presence = lt._conv(g, trunk, shape, 1, side, padding=valid, name='Identity_1')
    logit = lt._conv(g, trunk, shape, 1, side, padding=valid)
    prob = g.act([1, 1, 1, 1])
    g.op('LOGISTIC', [logit], [prob])
    tongue = g.act([1, 1], 'Identity_2')
    g.op('RESHAPE', [prob, g.ints([-1, 1])], [tongue])
    return g.build([x], [landmarks, presence, tongue])


def _const(g: lt.Graph, value: float, shape: list[int]) -> int:
    """A float16 constant of ``value`` everywhere, widened by a DEQUANTIZE as the published members hold theirs."""
    half = np.full(shape, value, dtype='<f2')
    src = g.tensor(shape, s.TensorType.FLOAT16, data=half.tobytes())
    dst = g.act(shape)
    g.op('DEQUANTIZE', [src], [dst])
    g.float16[dst] = half.astype(np.float32)
    return dst


def _layer_norm(g: lt.Graph, x: int, shape: list[int], eps: int) -> int:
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
    veps = g.act(reduced)
    g.op('ADD', [var, eps], [veps])
    inv = g.act(reduced)
    g.op('RSQRT', [veps], [inv])
    scale = g.act(shape)
    g.op('MUL', [inv, g.half([shape[-1]], 0.5)], [scale])
    a = g.act(shape)
    g.op('MUL', [x, scale], [a])
    b = g.act(shape)
    g.op('MUL', [neg, scale], [b])
    return _add(g, a, b, shape)


def _transpose(g: lt.Graph, x: int, shape: list[int]) -> int:
    y = g.act([*shape[:2], shape[3], shape[2]])
    g.op('TRANSPOSE', [x, g.ints([0, 1, 3, 2])], [y])
    return y


def _mixer(g: lt.Graph, x: int, tokens: int, eps: int) -> int:
    shape = [1, 1, tokens, CHANNELS]
    t_shape = [1, 1, CHANNELS, tokens]
    # token mixing between two transposes, the residual the layer norm's input
    flipped = _transpose(g, _layer_norm(g, x, shape, eps), shape)
    hidden = lt._conv(g, flipped, t_shape, HIDDEN_TOKENS, 1, fusedActivationFunction=1)
    back = _transpose(g, lt._conv(g, hidden, [1, 1, CHANNELS, HIDDEN_TOKENS], tokens, 1), t_shape)
    x = _add(g, back, x, shape)
    # channel mixing
    hidden = lt._conv(
        g, _layer_norm(g, x, shape, eps), shape, HIDDEN_CHANNELS, 1, fusedActivationFunction=1
    )
    out = lt._conv(g, hidden, [1, 1, tokens, HIDDEN_CHANNELS], CHANNELS, 1)
    return _add(g, out, x, shape)


def blendshapes() -> bytes:
    g = lt.Graph(np.random.default_rng(12))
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
    g.op('MUL', [whole, _const(g, 0.5, [1])], [scaled])
    t = _transpose(g, scaled, [1, 1, 146, 2])
    mixed = lt._conv(g, t, [1, 1, 2, 146], TOKEN_ROWS, 1)
    back = _transpose(g, mixed, [1, 1, 2, TOKEN_ROWS])
    tokens = lt._conv(g, back, [1, 1, TOKEN_ROWS, 2], CHANNELS, 1)
    count = TOKEN_ROWS + 1
    seq = g.act([1, 1, count, CHANNELS])
    g.op('CONCATENATION', [g.half([1, 1, 1, CHANNELS]), tokens], [seq], axis=-2)
    eps = _const(g, EPS, [1])
    for _ in range(BLOCKS):
        seq = _mixer(g, seq, count, eps)
    first = g.act([1, 1, 2, CHANNELS])
    g.op(
        'STRIDED_SLICE',
        [seq, g.ints([0, 0, 0, 0]), g.ints([0, 0, 2, 0]), g.ints([1, 1, 1, 1])],
        [first],
        beginMask=15,
        endMask=11,
    )
    token = g.act([1, 1, 1, CHANNELS])
    g.op(
        'STRIDED_SLICE',
        [first, g.ints([0, 0, 0, 0]), g.ints([0, 0, 1, 0]), g.ints([1, 1, 1, 1])],
        [token],
        beginMask=11,
        endMask=11,
    )
    head = lt._conv(g, token, [1, 1, 1, CHANNELS], 52, 1)
    prob = g.act([1, 1, 1, 52])
    g.op('LOGISTIC', [head], [prob])
    flat = g.act([1, 52])
    g.op('RESHAPE', [prob, g.ints([1, 52])], [flat])
    y = g.act([52], 'StatefulPartitionedCall:0')
    g.op(
        'STRIDED_SLICE',
        [flat, g.ints([0, 0]), g.ints([1, 52]), g.ints([1, 1])],
        [y],
        beginMask=2,
        endMask=2,
        shrinkAxisMask=1,
    )
    return g.build([x], [y])


def images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261212)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    out = {}
    for i in range(2):
        planes = [
            127 + 120 * np.sin((xx + 3 * i) / (2.0 + c)) * np.cos((yy + i) / (3.0 + c))
            for c in range(3)
        ]
        out[f'img{i}'] = np.clip(np.stack(planes, axis=-1), 0, 255).round()[None].astype(np.float32)
    out['img2'] = rng.integers(0, 256, (1, SIDE, SIDE, 3)).astype(np.float32)
    return out


def point_sets() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261213)
    base = rng.uniform(40.0, 220.0, (146, 2))
    return {
        f'pts{i}': (base + rng.normal(0, 4.0 * (i + 1), base.shape)).astype(np.float32)[None]
        for i in range(3)
    }


def litert(member: bytes, feed: np.ndarray) -> dict[str, np.ndarray]:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    it = Interpreter(
        model_content=member,
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]['index'], feed.astype(np.float32))
    it.invoke()
    return {d['name']: np.array(it.get_tensor(d['index'])) for d in it.get_output_details()}


def write(folder: Path, golden: dict[str, np.ndarray]) -> None:
    save_file(
        {k: np.ascontiguousarray(v) for k, v in golden.items()}, str(folder / 'golden.safetensors')
    )


def main() -> None:
    members = {lt.LANDMARKER: landmarker(), lt.BLENDSHAPES: blendshapes()}
    bundle = lt.bundle(members)
    pins = fl.Pins(
        sha256=hashlib.sha256(bundle).hexdigest(),
        members={k: hashlib.sha256(v).hexdigest() for k, v in members.items()},
        mirror={},
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / fl.BUNDLE
        path.write_bytes(bundle)
        for model, name, folder in (
            ('landmarker', 'facemesh_v2', 'tiny_facemesh'),
            ('blendshapes', 'blendshape_v2', 'tiny_blendshape'),
        ):
            src = fl.load_source(path, model, 'https://example.test/face_landmarker.task', pins)
            out = HERE / folder
            shutil.rmtree(out, ignore_errors=True)
            fl.convert(src, out, name)
            fl.verify(out, src, name, 1, fl.model_inputs(src))
            golden: dict[str, np.ndarray] = {}
            if model == 'landmarker':
                for key, image in images().items():
                    got = litert(members[lt.LANDMARKER], image / np.float32(255.0))
                    golden[f'{key}/input'] = image
                    golden[f'{key}/face_landmarks'] = got['Identity'].reshape(-1)
                    golden[f'{key}/presence_logit'] = got['Identity_1'].reshape(-1)
            else:
                for key, points in point_sets().items():
                    got = litert(members[lt.BLENDSHAPES], points)
                    golden[f'{key}/input'] = points
                    golden[f'{key}/scores'] = got['StatefulPartitionedCall:0'].reshape(-1)
            write(out, golden)
            print(f'{folder}: written')


if __name__ == '__main__':
    main()
