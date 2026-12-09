"""A NumPy FP32 forward of the converted PP-OCRv6 detector and recogniser, built only from the written
safetensors and the manifest's ``spec``: the converter's check against ONNX Runtime at every stage, and the
oracle the engine's host reference is held to through the committed fixtures.

Layouts are PyTorch's (NCHW, ``[out, in, kh, kw]`` weights). ``stages`` is the dict of arrays the converter's
``cuts`` name, batch of one, ``[C, H, W]`` (the recogniser's token tensors ``[T, C]``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


Tensors = Mapping[str, np.ndarray]
_ERF = np.vectorize(math.erf, otypes=[np.float64])


def _f32(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def conv(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    *,
    stride: tuple[int, int] = (1, 1),
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    depthwise: bool = False,
) -> np.ndarray:
    """``[N, C, H, W]`` convolved; ``pads`` are top, left, bottom, right."""
    kh, kw = w.shape[2:]
    xp = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    win = sliding_window_view(xp, (kh, kw), axis=(2, 3))[:, :, :: stride[0], :: stride[1]]
    if depthwise:
        out = np.einsum('nchwyx,cyx->nchw', win, w[:, 0], optimize=True)
    else:
        out = np.einsum('nchwyx,ocyx->nohw', win, w, optimize=True)
    if b is not None:
        out = out + b.reshape(1, -1, 1, 1)
    return _f32(out)


def relu(x: np.ndarray) -> np.ndarray:
    return _f32(np.maximum(x, 0))


def gelu(x: np.ndarray) -> np.ndarray:
    return _f32(x * 0.5 * (1.0 + _ERF(x.astype(np.float64) / math.sqrt(2.0))))


def swish(x: np.ndarray) -> np.ndarray:
    return _f32(x / (1.0 + np.exp(-x.astype(np.float64))))


def hard_sigmoid(x: np.ndarray) -> np.ndarray:
    return _f32(np.clip(x * np.float32(0.1666667) + np.float32(0.5), 0, 1))


def max_pool2_end(x: np.ndarray) -> np.ndarray:
    """2 x 2 at stride 1, padded at the end with minus infinity (``SAME_UPPER``)."""
    xp = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)), constant_values=-np.inf)
    win = sliding_window_view(xp, (2, 2), axis=(2, 3))
    return win.max(axis=(4, 5))


def up(x: np.ndarray, factor: int) -> np.ndarray:
    return x.repeat(factor, axis=2).repeat(factor, axis=3)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return _f32((x - mean) / np.sqrt(var + np.float32(eps)) * w + b)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return _f32(e / e.sum(axis=-1, keepdims=True))


def _stem_and_blocks(
    t: Tensors, spec: Mapping[str, Any], x: np.ndarray, stages: dict[str, np.ndarray]
) -> list[np.ndarray]:
    def layer(name: str, **kw: Any) -> np.ndarray:
        return conv(cur, t[f'{name}.weight'], t.get(f'{name}.bias'), **kw)

    cur = x
    a = relu(layer('stem.conv0', stride=(2, 2), pads=(1, 1, 1, 1)))
    cur = a
    b = relu(layer('stem.conv1', pads=(0, 0, 1, 1)))
    cur = b
    b = relu(layer('stem.conv2', pads=(0, 0, 1, 1)))
    cur = np.concatenate([max_pool2_end(a), b], axis=1)
    cur = relu(layer('stem.conv3', stride=(2, 2), pads=(1, 1, 1, 1)))
    stages['stem'] = cur[0]
    cur = relu(layer('pre'))
    stages['pre'] = cur[0]
    outs = []
    for i, blk in enumerate(spec['blocks']):
        name = f'blocks.{i}'
        stream = cur
        dw = conv(
            cur,
            t[f'{name}.dw.weight'],
            t[f'{name}.dw.bias'],
            stride=tuple(blk['stride']),
            pads=(1, 1, 1, 1),
            depthwise=True,
        )
        if blk['se']:
            gate = dw.mean(axis=(2, 3), keepdims=True)
            gate = relu(conv(gate, t[f'{name}.se1.weight'], t[f'{name}.se1.bias']))
            gate = hard_sigmoid(conv(gate, t[f'{name}.se2.weight'], t[f'{name}.se2.bias']))
            dw = dw * gate
        stream = dw
        h = gelu(conv(stream, t[f'{name}.pw1.weight'], t[f'{name}.pw1.bias']))
        y = conv(h, t[f'{name}.pw2.weight'], t[f'{name}.pw2.bias'])
        cur = y + stream if blk['residual'] else y
        stages[f'block{i}'] = cur[0]
        outs.append(cur)
    return outs


def _branch(t: Tensors, name: str, x: np.ndarray, k: int) -> np.ndarray:
    return conv(x, t[f'{name}.weight'], t[f'{name}.bias'], pads=(k // 2,) * 4)


def det_forward(t: Tensors, spec: Mapping[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    """``x`` is the normalised ``[1, 3, H, W]`` input; returns the stages and the map ``[1, H, W]``."""
    stages: dict[str, np.ndarray] = {}
    outs = _stem_and_blocks(t, spec, x, stages)
    feats = [outs[i] for i in spec['taps']]
    ins = [conv(f, t[f'neck.in{i}.weight'], None) for i, f in enumerate(feats)]
    p = [ins[3]]
    for i in (2, 1, 0):
        p.insert(0, ins[i] + up(p[0], 2))
        stages[f'fpn{i}'] = p[0][0]
    q = []
    for i in range(4):
        dw = conv(
            p[i],
            t[f'neck.lk{i}.dw.weight'],
            t[f'neck.lk{i}.dw.bias'],
            pads=(4,) * 4,
            depthwise=True,
        )
        q.append(conv(dw, t[f'neck.lk{i}.pw.weight'], t[f'neck.lk{i}.pw.bias']))
        stages[f'lk{i}'] = q[i][0]
    r = [q[0]]
    for i in range(3):
        d = conv(r[i], t[f'neck.down{i}.weight'], None, stride=(2, 2), pads=(1, 1, 1, 1))
        r.append(q[i + 1] + d)
        stages[f'bottom{i + 1}'] = r[-1][0]
    a = []
    for i in range(4):
        dw = conv(
            r[i],
            t[f'neck.refine{i}.dw.weight'],
            t[f'neck.refine{i}.dw.bias'],
            pads=(4,) * 4,
            depthwise=True,
        )
        s = conv(dw, t[f'neck.refine{i}.pw.weight'], t[f'neck.refine{i}.pw.bias'])
        stages[f'refine{i}'] = s[0]
        y = conv(s, t[f'neck.asf{i}.reduce.weight'], t[f'neck.asf{i}.reduce.bias'])
        for k in spec['neck']['ks']:
            y = _branch(t, f'neck.asf{i}.k{k}', y, k)
        y = relu(conv(y, t[f'neck.asf{i}.expand.weight'], t[f'neck.asf{i}.expand.bias']))
        a.append(s + y)
        stages[f'asf{i}'] = a[-1][0]
    joined = np.concatenate([up(a[3], 8), up(a[2], 4), up(a[1], 2), a[0]], axis=1)
    stages['joined'] = joined[0]
    h = relu(conv(joined, t['head.conv.weight'], t['head.conv.bias'], pads=(1,) * 4))
    h = relu(_conv_transpose(h, t['head.up1.weight'], t['head.up1.bias']))
    h = _conv_transpose(h, t['head.up2.weight'], t['head.up2.bias'])
    stages['map'] = (1.0 / (1.0 + np.exp(-h.astype(np.float64)))).astype(np.float32)[0]
    return stages


def _conv_transpose(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``ConvTranspose`` 2 x 2 at stride 2: each pixel writes a 2 x 2 block."""
    n, _, h, wd = x.shape
    out = np.einsum('nchw,coyx->nohywx', x, w, optimize=True).reshape(n, w.shape[1], 2 * h, 2 * wd)
    return _f32(out + b.reshape(1, -1, 1, 1))


def rec_forward(t: Tensors, spec: Mapping[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    """``x`` is the normalised ``[1, 3, 48, W]`` input; returns the stages, ``logits`` and ``probabilities``
    (``[T, classes]``)."""
    stages: dict[str, np.ndarray] = {}
    outs = _stem_and_blocks(t, spec, x, stages)
    last = outs[-1]
    n, c, h, w = last.shape
    pooled = (
        last[:, :, : h // 3 * 3, : w // 2 * 2].reshape(n, c, h // 3, 3, w // 2, 2).mean(axis=(3, 5))
    )
    s0 = swish(conv(pooled, t['tail.a.weight'], t['tail.a.bias']))
    s1 = swish(conv(pooled, t['tail.b.weight'], t['tail.b.bias']))
    s2 = swish(conv(s1, t['tail.dw.weight'], t['tail.dw.bias'], pads=(0, 3, 0, 3), depthwise=True))
    feat = s1 + s2
    stages.update(tail_a=s0[0], tail_b=s1[0], tail_dw=s2[0], tail=feat[0])
    tokens = feat[0, :, 0, :].T  # [T, C]
    stages['tokens'] = tokens
    heads = spec['heads']
    for i, layer in enumerate(spec['layers']):
        name = f'layers.{i}'
        ln = layer_norm(tokens, t[f'{name}.ln1.weight'], t[f'{name}.ln1.bias'], layer['eps'][0])
        qkv = ln @ t[f'{name}.qkv.weight'].T + t[f'{name}.qkv.bias']
        steps, width = qkv.shape[0], qkv.shape[1] // 3
        qkv = qkv.reshape(steps, 3, heads, width // heads).transpose(1, 2, 0, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = softmax((q * np.float32((width // heads) ** -0.5)) @ k.transpose(0, 2, 1))
        ctx = (att @ v).transpose(1, 0, 2).reshape(steps, width)
        tokens = tokens + (ctx @ t[f'{name}.proj.weight'].T + t[f'{name}.proj.bias'])
        ln = layer_norm(tokens, t[f'{name}.ln2.weight'], t[f'{name}.ln2.bias'], layer['eps'][1])
        hid = swish(ln @ t[f'{name}.fc1.weight'].T + t[f'{name}.fc1.bias'])
        tokens = (tokens + (hid @ t[f'{name}.fc2.weight'].T + t[f'{name}.fc2.bias'])).astype(
            np.float32
        )
        stages[f'layer{i}'] = tokens
    normed = layer_norm(tokens, t['norm.weight'], t['norm.bias'], spec['norm_eps'])
    feats = normed + s0[0, :, 0, :].T
    stages['features'] = feats.astype(np.float32)
    logits = (feats @ t['head.weight'].T + t['head.bias']).astype(np.float32)
    stages['logits'] = logits
    stages['probabilities'] = softmax(logits)
    return stages
