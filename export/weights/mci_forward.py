"""The MobileCLIP image tower (FastViT ``MCi``) computed from the converted tensors alone.

``weights.mobileclip`` writes the tensors of a reparameterised, folded tower (names and shapes in
``expected_shapes``); this module runs them, with torch's functional ops only (no ``mobileclip`` or ``timm``
class), so a check against the source model is a check of the file: the structural reparameterisation, the batch
norm folds and the layer-scale folds are all in the written numbers. NCHW like PyTorch. Each stage's output is
returned for the per-module comparison.

Docs read: ml-mobileclip 0.1.0 (``mobileclip/models/mci.py``, ``modules/common/mobileone.py``,
``modules/image/replknet.py``, ``image_projection.py``); PyTorch ``F.conv2d``, ``F.gelu``,
``F.scaled_dot_product_attention``.
"""

from __future__ import annotations

from typing import Any

import numpy as np


_MIN_STAGES = 2


def stage_names(spec: dict[str, Any]) -> list[str]:
    """The comparison points, in forward order."""
    names = ['stem']
    for i in range(len(spec['layers'])):
        if spec['cpe_stages'][i]:
            names.append(f'cpe{i}')
        names.append(f'stage{i}')
        if i < len(spec['layers']) - 1:
            names.append(f'down{i}')
    return [*names, 'head_conv']


def _se(prefix: str, channels: int, rd: int) -> dict[str, tuple[int, ...]]:
    return {
        f'{prefix}.reduce.weight': (rd, channels),
        f'{prefix}.reduce.bias': (rd,),
        f'{prefix}.expand.weight': (channels, rd),
        f'{prefix}.expand.bias': (channels,),
    }


def expected_shapes(spec: dict[str, Any], se_widths: dict[str, int]) -> dict[str, tuple[int, ...]]:
    """Every tensor of the converted tower: the architecture's names and shapes.

    ``se_widths`` holds the squeeze width of each squeeze-excite block by its prefix (``downs.1.se``,
    ``head.se``): the one number the source module defines that the spec does not derive.
    """
    dims, layers = spec['embed_dims'], spec['layers']
    c0 = dims[0]
    out: dict[str, tuple[int, ...]] = {
        'stem.0.weight': (c0, 3, 3, 3),
        'stem.0.bias': (c0,),
        'stem.1.weight': (c0, 1, 3, 3),
        'stem.1.bias': (c0,),
        'stem.2.weight': (c0, c0),
        'stem.2.bias': (c0,),
    }
    for i, count in enumerate(layers):
        c = dims[i]
        hidden = int(c * spec['mlp_ratio'])
        if spec['cpe_stages'][i]:
            k = spec['cpe_kernel']
            out[f'cpe{i}.weight'] = (c, 1, k, k)
            out[f'cpe{i}.bias'] = (c,)
        for j in range(count):
            p = f'stages.{i}.{j}'
            if spec['token_mixers'][i] == 'repmixer':
                k = spec['repmixer_kernel']
                out[f'{p}.mixer.weight'] = (c, 1, k, k)
                out[f'{p}.mixer.bias'] = (c,)
            else:
                out[f'{p}.qkv.weight'] = (3 * c, c)
                out[f'{p}.qkv.bias'] = (3 * c,)
                out[f'{p}.proj.weight'] = (c, c)
                out[f'{p}.proj.bias'] = (c,)
            k = spec['ffn_kernel']
            out[f'{p}.dw.weight'] = (c, 1, k, k)
            out[f'{p}.dw.bias'] = (c,)
            out[f'{p}.fc1.weight'] = (hidden, c)
            out[f'{p}.fc1.bias'] = (hidden,)
            out[f'{p}.fc2.weight'] = (c, hidden)
            out[f'{p}.fc2.bias'] = (c,)
        if i < len(layers) - 1:
            n, k = dims[i + 1], spec['down_kernel']
            out[f'downs.{i}.dw.weight'] = (n, 1, k, k)
            out[f'downs.{i}.dw.bias'] = (n,)
            if spec['se_downsamples'][i + 1]:
                out |= _se(f'downs.{i}.se', n, se_widths[f'downs.{i}.se'])
            out[f'downs.{i}.pw.weight'] = (n, n)
            out[f'downs.{i}.pw.bias'] = (n,)
    last = dims[-1]
    wide = int(last * spec['head_ratio'])
    k = spec['head_kernel']
    out['head.dw.weight'] = (wide, 1, k, k)
    out['head.dw.bias'] = (wide,)
    out |= _se('head.se', wide, se_widths['head.se'])
    out['head.proj'] = (wide, spec['output_dim'])
    return out


def _conv(f: Any, x: Any, t: dict[str, Any], name: str, *, stride: int = 1, groups: int = 1) -> Any:
    w = t[f'{name}.weight']
    if w.ndim == 2:  # a 1x1 convolution kept as a matrix
        w = w[:, :, None, None]
    return f.conv2d(x, w, t[f'{name}.bias'], stride=stride, padding=w.shape[-1] // 2, groups=groups)


def _squeeze_excite(f: Any, x: Any, t: dict[str, Any], prefix: str) -> Any:
    pooled = x.mean(dim=(2, 3))
    hidden = f.relu(f.linear(pooled, t[f'{prefix}.reduce.weight'], t[f'{prefix}.reduce.bias']))
    gate = f.linear(hidden, t[f'{prefix}.expand.weight'], t[f'{prefix}.expand.bias']).sigmoid()
    return x * gate[:, :, None, None]


def _ffn(f: Any, x: Any, t: dict[str, Any], p: str, channels: int) -> Any:
    h = _conv(f, x, t, f'{p}.dw', groups=channels)
    h = f.gelu(_conv(f, h, t, f'{p}.fc1'))
    return _conv(f, h, t, f'{p}.fc2')


def _attention(f: Any, x: Any, t: dict[str, Any], p: str, head_dim: int) -> Any:
    b, c, h, w = x.shape
    tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]
    qkv = f.linear(tokens, t[f'{p}.qkv.weight'], t[f'{p}.qkv.bias'])
    q, k, v = qkv.reshape(b, h * w, 3, c // head_dim, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    ctx = f.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, c)
    out = f.linear(ctx, t[f'{p}.proj.weight'], t[f'{p}.proj.bias'])
    return out.transpose(1, 2).reshape(b, c, h, w)


def forward(
    spec: dict[str, Any], tensors: dict[str, np.ndarray], image: np.ndarray
) -> dict[str, np.ndarray]:
    """One ``uint8`` image ``[3, S, S]`` through the converted tower: each stage's output (``[C, H, W]``),
    ``pooled`` (``[C]``), ``projected`` and the L2-normalised ``embedding``."""
    import torch
    import torch.nn.functional as f

    t = {k: torch.from_numpy(v).double() for k, v in tensors.items()}
    x = torch.from_numpy(image.astype(np.float64) / spec['input_scale'])[None]
    out: dict[str, np.ndarray] = {}

    def keep(name: str, value: Any) -> None:
        out[name] = value.numpy()[0].astype(np.float32)

    c0 = spec['embed_dims'][0]
    x = f.gelu(f.conv2d(x, t['stem.0.weight'], t['stem.0.bias'], stride=2, padding=1))
    x = f.gelu(f.conv2d(x, t['stem.1.weight'], t['stem.1.bias'], stride=2, padding=1, groups=c0))
    x = f.gelu(_conv(f, x, t, 'stem.2'))
    keep('stem', x)
    for i, count in enumerate(spec['layers']):
        c = spec['embed_dims'][i]
        if spec['cpe_stages'][i]:
            x = _conv(f, x, t, f'cpe{i}', groups=c)
            keep(f'cpe{i}', x)
        for j in range(count):
            p = f'stages.{i}.{j}'
            if spec['token_mixers'][i] == 'repmixer':
                x = _conv(f, x, t, f'{p}.mixer', groups=c)
            else:
                x = x + _attention(f, x, t, p, spec['head_dim'])
            x = x + _ffn(f, x, t, p, c)
        keep(f'stage{i}', x)
        if i < len(spec['layers']) - 1:
            n = spec['embed_dims'][i + 1]
            x = _conv(f, x, t, f'downs.{i}.dw', stride=spec['down_stride'], groups=c)
            if spec['se_downsamples'][i + 1]:
                x = _squeeze_excite(f, x, t, f'downs.{i}.se')
            x = f.gelu(x)
            x = f.gelu(_conv(f, x, t, f'downs.{i}.pw'))
            assert x.shape[1] == n
            keep(f'down{i}', x)
    x = _conv(f, x, t, 'head.dw', groups=spec['embed_dims'][-1])
    x = f.gelu(_squeeze_excite(f, x, t, 'head.se'))
    keep('head_conv', x)
    pooled = x.mean(dim=(2, 3))
    projected = pooled @ t['head.proj']
    out['pooled'] = pooled.numpy()[0].astype(np.float32)
    out['projected'] = projected.numpy()[0].astype(np.float32)
    out['embedding'] = f.normalize(projected, dim=-1).numpy()[0].astype(np.float32)
    return out
