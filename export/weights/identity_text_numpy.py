"""A NumPy forward of the identity text line reader (``cct-s-v2-global-model`` of ``fast-plate-ocr``),
built only from ``model.json``'s ``spec`` and the safetensors tensors (plan section 6.6).

This is the converter's check that the file alone reproduces the source framework: nothing here imports
ONNX or a framework. The network is a compact convolutional transformer (CCT) over one 64 x 128 RGB
plate crop:

- a convolutional stem: ``conv3x3 + SiLU``, a max-blur pool (``MaxPool 2x2`` stride 1 with its padding at
  the end, then a fixed 3 x 3 depthwise blur at stride 2, padding at the end), and three more
  ``conv3x3 + SiLU``;
- the patch embedding: a 2 x 2 stride-2 convolution to the token width and SiLU (the source graph unfolds
  the patches with a constant one-hot convolution and applies a dense layer; the converter folds the two,
  a permutation of the dense weights), then a learned position embedding;
- ``layers`` pre-norm blocks, each ``x + attn(dyt(x))`` then ``x + mlp(dyt(x))``, where ``dyt`` is dynamic
  tanh, ``gamma * tanh(alpha * x) + beta``, and the MLP is two dense layers each followed by SiLU;
- the token reducer: ``slots`` learned queries attend over the tokens, plus the queries themselves, then a
  ``dyt``;
- ``post_layers`` blocks over the ``slots`` tokens;
- one dense layer to the alphabet and a softmax per slot.

The arithmetic after the stem is float64 on purpose, as in ``pe_numpy``: it is the exact reference the
float32 source graph is compared against. The Rust ``reference`` module of ``vit_rs`` (``cct``) mirrors
these functions op by op.

Sources: ``fast-plate-ocr`` 1.1.0 (``train/model/models/cct.py`` and ``layer_blocks.py`` as exported:
``cct_s_v2_global.onnx``, read by ``weights.identity_text``); Dynamic Tanh, Zhu et al., "Transformers
without Normalization" (CVPR 2025).
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import Any

import numpy as np

from weights.common import ConversionError
from weights.yolo_numpy import conv2d, silu


Spec = Mapping[str, Any]
Tensors = Mapping[str, np.ndarray]
_F32 = np.float32
_F64 = np.float64


def block_names(spec: Spec) -> list[str]:
    """The prefixes of the transformer blocks, in order: the blocks over the patches, then the blocks over
    the reduced tokens."""
    return [f'blocks.{i}' for i in range(spec['layers'])] + [
        f'post.{i}' for i in range(spec['post_layers'])
    ]


def expected_shapes(spec: Spec) -> dict[str, tuple[int, ...]]:
    """Every tensor the spec needs, with its shape (nothing else is expected in the file)."""
    w, tokens, slots, classes = spec['width'], spec['tokens'], spec['slots'], spec['classes']
    hidden = int(w * spec['mlp_ratio'])
    shapes: dict[str, tuple[int, ...]] = {}
    channels = [spec['input_channels'], *spec['stem_channels']]
    for i, (cin, cout) in enumerate(pairwise(channels)):
        shapes[f'stem.{i}.weight'] = (cout, cin, 3, 3)
        shapes[f'stem.{i}.bias'] = (cout,)
    shapes['stem.blur.weight'] = (spec['stem_channels'][0], 1, 3, 3)
    shapes['embed.weight'] = (w, spec['stem_channels'][-1], spec['patch'], spec['patch'])
    shapes['embed.bias'] = (w,)
    shapes['pos_embed'] = (tokens, w)

    def dyt(prefix: str) -> None:
        shapes[f'{prefix}.alpha'] = (1,)
        shapes[f'{prefix}.weight'] = (w,)
        shapes[f'{prefix}.bias'] = (w,)

    def dense(prefix: str, out: int, inp: int) -> None:
        shapes[f'{prefix}.weight'] = (out, inp)
        shapes[f'{prefix}.bias'] = (out,)

    for prefix in block_names(spec):
        dyt(f'{prefix}.norm1')
        dense(f'{prefix}.attn.qkv', 3 * w, w)
        dense(f'{prefix}.attn.out', w, w)
        dyt(f'{prefix}.norm2')
        dense(f'{prefix}.mlp.fc1', hidden, w)
        dense(f'{prefix}.mlp.fc2', w, hidden)
    shapes['reducer.query'] = (slots, w)
    dense('reducer.attn.q', w, w)
    dense('reducer.attn.kv', 2 * w, w)
    dense('reducer.attn.out', w, w)
    dyt('reducer.norm')
    dense('head', classes, w)
    return shapes


# ----------------------------------------------------------------------------------------------- ops


def max_blur_pool(x: np.ndarray, blur: np.ndarray) -> np.ndarray:
    """``MaxPool2d(2, stride=1)`` padded by one at the end (padding counts as minus infinity), then a
    depthwise 3 x 3 stride-2 convolution of ``blur`` padded by one at the end (zeros). NCHW, no bias."""
    n, c, h, w = x.shape
    padded = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)), constant_values=-np.inf)
    pooled = np.maximum.reduce([padded[:, :, a : a + h, b : b + w] for a in (0, 1) for b in (0, 1)])
    padded = np.pad(pooled, ((0, 0), (0, 0), (0, 1), (0, 1)))
    oh, ow = (h + 1 - 3) // 2 + 1, (w + 1 - 3) // 2 + 1
    out = np.zeros((n, c, oh, ow), dtype=_F32)
    for ky in range(3):
        for kx in range(3):
            tap = padded[:, :, ky : ky + 2 * oh : 2, kx : kx + 2 * ow : 2]
            out += tap * blur[:, 0, ky, kx].reshape(1, -1, 1, 1)
    return out


def dyt(x: np.ndarray, alpha: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Dynamic tanh: ``gamma * tanh(alpha * x) + beta`` with a scalar ``alpha``."""
    return np.asarray(gamma * np.tanh(float(alpha[0]) * x) + beta)


def _silu64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x / (1.0 + np.exp(-x)))


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return np.asarray(e / e.sum(axis=axis, keepdims=True))


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, heads: int) -> np.ndarray:
    """Multi-head attention over ``[lq, w]`` queries and ``[lk, w]`` keys and values, no mask; the scale
    is ``head_dim ** -0.5``."""
    lq, w = q.shape
    hd = w // heads
    qh = q.reshape(lq, heads, hd).transpose(1, 0, 2)
    kh = k.reshape(k.shape[0], heads, hd).transpose(1, 0, 2)
    vh = v.reshape(v.shape[0], heads, hd).transpose(1, 0, 2)
    scores = (qh @ kh.transpose(0, 2, 1)) * (hd**-0.5)
    return np.asarray((_softmax(scores, 2) @ vh).transpose(1, 0, 2).reshape(lq, w))


class CctNumpy:
    """``run(image)`` returns every cut point the converter compares and the per-slot probabilities."""

    def __init__(self, spec: Spec, tensors: Tensors) -> None:
        self.spec = spec
        self.t = {name: np.asarray(a) for name, a in tensors.items()}
        expected = expected_shapes(spec)
        wrong = sorted(n for n, s in expected.items() if tuple(self.t[n].shape) != s)
        if wrong:
            raise ConversionError(f'tensors of the wrong shape: {wrong}')

    def _dyt(self, x: np.ndarray, prefix: str) -> np.ndarray:
        t = self.t
        return dyt(
            x,
            t[f'{prefix}.alpha'].astype(_F64),
            t[f'{prefix}.weight'].astype(_F64),
            t[f'{prefix}.bias'].astype(_F64),
        )

    def _dense(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return x @ self.t[f'{prefix}.weight'].astype(_F64).T + self.t[f'{prefix}.bias'].astype(_F64)

    def _block(self, x: np.ndarray, prefix: str, heads: int) -> np.ndarray:
        w = self.spec['width']
        qkv = self._dense(self._dyt(x, f'{prefix}.norm1'), f'{prefix}.attn.qkv')
        ctx = attention(qkv[:, :w], qkv[:, w : 2 * w], qkv[:, 2 * w :], heads)
        x = x + self._dense(ctx, f'{prefix}.attn.out')
        h = _silu64(self._dense(self._dyt(x, f'{prefix}.norm2'), f'{prefix}.mlp.fc1'))
        return np.asarray(x + _silu64(self._dense(h, f'{prefix}.mlp.fc2')))

    def stem(self, image: np.ndarray) -> np.ndarray:
        """``[C, H, W]`` after the stem, float32 (the convolutions' own precision)."""
        spec, t = self.spec, self.t
        x = (image.astype(_F32) / _F32(255.0))[None]
        for i in range(len(spec['stem_channels'])):
            x = silu(conv2d(x, t[f'stem.{i}.weight'], t[f'stem.{i}.bias'], (1, 1), (1, 1), 1))
            if i == 0:
                x = max_blur_pool(x, t['stem.blur.weight'])
        return np.asarray(x[0])

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """The stages of one ``uint8`` ``[3, H, W]`` RGB image: ``stem`` ``[C, h, w]``, ``embedded`` and
        ``block.i`` ``[tokens, width]``, ``reduced`` and ``post.i`` ``[slots, width]``, ``plate`` the
        probabilities ``[slots, classes]``."""
        spec = self.spec
        w, heads = spec['width'], spec['heads']
        out: dict[str, np.ndarray] = {'stem': self.stem(image)}
        patch = spec['patch']
        # embed: the patch convolution (stride = kernel) and SiLU, tokens in raster order.
        feats = conv2d(
            out['stem'][None],
            self.t['embed.weight'],
            self.t['embed.bias'],
            (patch, patch),
            (0, 0),
            1,
        )[0]
        x = _silu64(feats.astype(_F64).reshape(w, -1).T) + self.t['pos_embed'].astype(_F64)
        out['embedded'] = x
        for i in range(spec['layers']):
            x = self._block(x, f'blocks.{i}', heads)
            out[f'block.{i}'] = x
        query = self.t['reducer.query'].astype(_F64)
        kv = self._dense(x, 'reducer.attn.kv')
        ctx = attention(
            self._dense(query, 'reducer.attn.q'), kv[:, :w], kv[:, w:], spec['reducer_heads']
        )
        x = self._dyt(self._dense(ctx, 'reducer.attn.out') + query, 'reducer.norm')
        out['reduced'] = x
        for i in range(spec['post_layers']):
            x = self._block(x, f'post.{i}', heads)
            out[f'post.{i}'] = x
        out['plate'] = _softmax(self._dense(x, 'head'), 1)
        return out
