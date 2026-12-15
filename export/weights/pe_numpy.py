"""A NumPy forward of the PE-Core vision tower in float64, built only from ``model.json``'s ``spec`` and
the safetensors tensors (plan section 6.6).

This is the converter's check that the file alone reproduces the source framework: nothing here
imports torch or reads a pickle. It runs the model the way the native engine does, so the shipped
layout is proved against PyTorch here too: the query and key channels of every head are permuted
(even channels, then odd) and the rotary embedding is the half-split
form ``x * cos + concat(-x[half:], x[:half]) * sin`` over tables permuted the same way. The file
itself keeps PyTorch's layouts and FP32 tensors. The arithmetic is float64 on purpose, and
``weights.pe`` judges it against a float64 copy of the PyTorch model (``reference_model``): PyTorch's float32
forward carries about 1e-3 of its own rounding noise, relative to the largest value, at the final norm of the
real ViT-L (measured: float32 against float64 1.7e-4 to 9e-4, this forward against float64 7e-6), so it is
not an exact reference at the 1e-4 bar. The Rust ``reference`` module of ``vit_rs`` mirrors these
functions op by op, but in PyTorch's interleaved form.

Sources: ``perception_models`` at 3e352cc, ``core/vision_encoder/pe.py`` (``VisionTransformer``,
``SelfAttention``, ``AttentionPooling``, ``_sample_abs_posemb``) and ``rope.py`` (``Rope2D``,
``RotaryEmbedding``); PyTorch ``F.interpolate`` (``mode="bilinear"``, ``align_corners=False``).
"""

from __future__ import annotations

from collections.abc import Mapping
from math import erf
from typing import Any

import numpy as np


Spec = Mapping[str, Any]
Tensors = Mapping[str, np.ndarray]
_F32 = np.float32  # PyTorch's arithmetic in the position-embedding resampling
_F64 = np.float64  # everything else: the NumPy forward is the exact reference
_ERF = np.vectorize(erf, otypes=[np.float64])


def expected_shapes(spec: Spec) -> dict[str, tuple[int, ...]]:
    """Every tensor the spec needs, with its shape (nothing else is expected in the file)."""
    w, hidden, pool_hidden = spec['width'], _mlp_width(spec), _pool_mlp_width(spec)
    grid = spec['pretrain_image_size'] // spec['patch_size']
    shapes: dict[str, tuple[int, ...]] = {
        'conv1.weight': (w, 3, spec['patch_size'], spec['patch_size']),
        'class_embedding': (w,),
        'positional_embedding': (grid * grid + 1, w),
        'ln_pre.weight': (w,),
        'ln_pre.bias': (w,),
    }

    def attn(prefix: str) -> None:
        shapes[f'{prefix}.in_proj_weight'] = (3 * w, w)
        shapes[f'{prefix}.in_proj_bias'] = (3 * w,)
        shapes[f'{prefix}.out_proj.weight'] = (w, w)
        shapes[f'{prefix}.out_proj.bias'] = (w,)

    def mlp(prefix: str, width: int) -> None:
        shapes[f'{prefix}.c_fc.weight'] = (width, w)
        shapes[f'{prefix}.c_fc.bias'] = (width,)
        shapes[f'{prefix}.c_proj.weight'] = (w, width)
        shapes[f'{prefix}.c_proj.bias'] = (w,)

    for i in range(spec['layers']):
        block = f'transformer.resblocks.{i}'
        for norm in ('ln_1', 'ln_2'):
            shapes[f'{block}.{norm}.weight'] = (w,)
            shapes[f'{block}.{norm}.bias'] = (w,)
        attn(f'{block}.attn')
        mlp(f'{block}.mlp', hidden)
    shapes['ln_post.weight'] = (w,)
    shapes['ln_post.bias'] = (w,)
    shapes['attn_pool.probe'] = (1, 1, w)
    attn('attn_pool.attn')
    shapes['attn_pool.layernorm.weight'] = (w,)
    shapes['attn_pool.layernorm.bias'] = (w,)
    mlp('attn_pool.mlp', pool_hidden)
    shapes['proj'] = (w, spec['output_dim'])
    return shapes


def _mlp_width(spec: Spec) -> int:
    return int(spec['width'] * spec['mlp_ratio'])


def _pool_mlp_width(spec: Spec) -> int:
    return int(spec['width'] * spec['pool_mlp_ratio'])


# ------------------------------------------------------------------------------------------ tables


def head_permutation(head_dim: int) -> list[int]:
    """Channel order that moves the even channels of a head before the odd ones."""
    return [*range(0, head_dim, 2), *range(1, head_dim, 2)]


def interpolate_grid(table: np.ndarray, g_out: tuple[int, int]) -> np.ndarray:
    """``[g_in * g_in, c]`` resampled to ``[gh * gw, c]``, ``g_out = (gh, gw)``, as ``F.interpolate(bilinear,
    align_corners=False)`` does: source coordinate ``(o + 0.5) * g_in / size - 0.5`` clamped at 0, per axis."""
    g_in = round(len(table) ** 0.5)
    gh, gw = g_out
    if (g_in, g_in) == (gh, gw):
        return table
    grid = table.reshape(g_in, g_in, -1)

    def axis(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        source = np.maximum(
            (np.arange(size, dtype=_F32) + _F32(0.5)) * _F32(g_in / size) - _F32(0.5), 0
        )
        first = np.minimum(source.astype(np.int64), g_in - 1)
        return first, np.minimum(first + 1, g_in - 1), (source - first).astype(_F32)

    y0, y1, wy = axis(gh)
    x0, x1, wx = axis(gw)
    wx_, wy_ = wx[None, :, None], wy[:, None, None]
    top = grid[y0][:, x0] * (1 - wx_) + grid[y0][:, x1] * wx_
    bottom = grid[y1][:, x0] * (1 - wx_) + grid[y1][:, x1] * wx_
    return np.asarray((top * (1 - wy_) + bottom * wy_).reshape(gh * gw, -1), dtype=_F32)


def rope_tables(spec: Spec, grid: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """``(cos, sin)`` ``[tokens, head_dim]`` of the bucket's ``(gh, gw)`` grid, in the shipped half-split channel order.

    ``Rope2D.update_grid``: positions ``1..gw`` along the columns and ``1..gh`` down the rows, x-axis angles in the first half of the channels and
    y-axis angles in the second, each frequency repeated for its pair, the class token's angles zero.
    """
    head_dim = spec['width'] // spec['heads']
    dim = head_dim // 2
    freqs = 1.0 / spec['rope_theta'] ** (np.arange(0, dim, 2)[: dim // 2] / dim)
    pair = np.repeat(freqs, 2)
    gh, gw = grid
    x_angles = np.broadcast_to((np.arange(gw) + 1.0)[None, :, None] * pair, (gh, gw, dim))
    y_angles = np.broadcast_to((np.arange(gh) + 1.0)[:, None, None] * pair, (gh, gw, dim))
    angles = np.concatenate([x_angles, y_angles], axis=-1).reshape(gh * gw, head_dim)
    angles = np.concatenate([np.zeros((1, head_dim)), angles])[:, head_permutation(head_dim)]
    return np.cos(angles).astype(_F64), np.sin(angles).astype(_F64)


# -------------------------------------------------------------------------------------------- ops


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = x64.mean(-1, keepdims=True)
    var = ((x64 - mean) ** 2).mean(-1, keepdims=True)
    return np.asarray(((x64 - mean) / np.sqrt(var + eps)) * w + b, dtype=_F64)


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(x @ w.T + b, dtype=_F64)


def gelu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.asarray(0.5 * x64 * (1.0 + _ERF(x64 / np.sqrt(2.0))), dtype=_F64)


def softmax_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """``q [H, Lq, D]``, ``k`` and ``v`` ``[H, Lk, D]``."""
    scores = (q @ k.transpose(0, 2, 1)).astype(np.float64) * scale
    scores -= scores.max(-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(-1, keepdims=True)
    return np.asarray(weights @ v.astype(np.float64), dtype=_F64)


def _heads(x: np.ndarray, heads: int) -> np.ndarray:
    tokens, width = x.shape
    return x.reshape(tokens, heads, width // heads).transpose(1, 0, 2)


def _merge(x: np.ndarray) -> np.ndarray:
    heads, tokens, dim = x.shape
    return x.transpose(1, 0, 2).reshape(tokens, heads * dim)


def permute_qk(values: np.ndarray, width: int, heads: int) -> np.ndarray:
    """``in_proj_weight`` rows (or ``in_proj_bias`` entries) with the query and key channels of every
    head in the half-split order; the value rows are untouched."""
    head_dim = width // heads
    order = head_permutation(head_dim)
    out = values.copy()
    for section in range(2):
        for head in range(heads):
            base = section * width + head * head_dim
            out[base : base + head_dim] = values[[base + c for c in order]]
    return out


# ------------------------------------------------------------------------------------------ model


class PeNumpy:
    """The vision tower of a converted folder, in NumPy FP32."""

    def __init__(self, spec: Spec, tensors: Tensors) -> None:
        self.spec = spec
        self.t = {name: np.asarray(value, dtype=_F64) for name, value in tensors.items()}

    def _norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return layer_norm(
            x, self.t[f'{prefix}.weight'], self.t[f'{prefix}.bias'], self.spec['ln_eps']
        )

    def _mlp(self, x: np.ndarray, prefix: str) -> np.ndarray:
        t = self.t
        hidden = gelu(linear(x, t[f'{prefix}.c_fc.weight'], t[f'{prefix}.c_fc.bias']))
        return linear(hidden, t[f'{prefix}.c_proj.weight'], t[f'{prefix}.c_proj.bias'])

    def _rotate(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        return np.asarray(x * cos + rotated * sin, dtype=_F64)

    def _block_attention(
        self, x: np.ndarray, prefix: str, tables: tuple[np.ndarray, np.ndarray]
    ) -> np.ndarray:
        s, t = self.spec, self.t
        w, heads = s['width'], s['heads']
        weight = permute_qk(t[f'{prefix}.in_proj_weight'], w, heads)
        bias = permute_qk(t[f'{prefix}.in_proj_bias'], w, heads)
        qkv = linear(x, weight, bias)
        cos, sin = tables
        q, k, v = (_heads(qkv[:, i * w : (i + 1) * w], heads) for i in range(3))
        q, k = self._rotate(q, cos, sin), self._rotate(k, cos, sin)
        ctx = _merge(softmax_attention(q, k, v, (w // heads) ** -0.5))
        return linear(ctx, t[f'{prefix}.out_proj.weight'], t[f'{prefix}.out_proj.bias'])

    def _pool(self, tokens: np.ndarray) -> np.ndarray:
        s, t = self.spec, self.t
        w, heads = s['width'], s['pool_heads']
        weight, bias = t['attn_pool.attn.in_proj_weight'], t['attn_pool.attn.in_proj_bias']
        q = linear(t['attn_pool.probe'].reshape(1, w), weight[:w], bias[:w])
        k = linear(tokens, weight[w : 2 * w], bias[w : 2 * w])
        v = linear(tokens, weight[2 * w :], bias[2 * w :])
        ctx = _merge(
            softmax_attention(
                _heads(q, heads), _heads(k, heads), _heads(v, heads), (w // heads) ** -0.5
            )
        )
        out = linear(ctx, t['attn_pool.attn.out_proj.weight'], t['attn_pool.attn.out_proj.bias'])
        return np.asarray(
            out + self._mlp(self._norm(out, 'attn_pool.layernorm'), 'attn_pool.mlp'), dtype=_F64
        )

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """One ``uint8`` image ``[3, H, W]`` (``H`` and ``W`` whole patches) to its stages: ``embedded`` and ``normed`` ``[tokens,
        width]``, ``block.<i>`` residual streams, ``pooled`` ``[width]`` and the L2-normalised
        ``embedding`` ``[output_dim]``."""
        s, t = self.spec, self.t
        w, p = s['width'], s['patch_size']
        grid = (image.shape[-2] // p, image.shape[-1] // p)
        gh, gw = grid
        x = ((image.astype(_F64) / _F64(255.0)) - _F64(0.5)) / _F64(0.5)
        patches = x.reshape(3, gh, p, gw, p).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 3 * p * p)
        tokens = (patches @ t['conv1.weight'].reshape(w, -1).T).astype(_F64)
        pos = t['positional_embedding']
        tokens = np.concatenate([t['class_embedding'][None], tokens]) + np.concatenate(
            [pos[:1], interpolate_grid(pos[1:], grid)]
        )
        out: dict[str, np.ndarray] = {}
        x = self._norm(tokens.astype(_F64), 'ln_pre')
        out['embedded'] = x
        tables = rope_tables(s, grid)
        for i in range(s['layers']):
            block = f'transformer.resblocks.{i}'
            x = x + self._block_attention(self._norm(x, f'{block}.ln_1'), f'{block}.attn', tables)
            x = x + self._mlp(self._norm(x, f'{block}.ln_2'), f'{block}.mlp')
            out[f'block.{i}'] = x
        out['normed'] = x = self._norm(x, 'ln_post')
        out['pooled'] = pooled = self._pool(x)[0]
        projected = (pooled @ t['proj']).astype(np.float64)
        out['embedding'] = (projected / max(np.linalg.norm(projected), 1e-12)).astype(_F64)
        return out
