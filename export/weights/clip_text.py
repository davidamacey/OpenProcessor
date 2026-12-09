"""The CLIP-style text tower of MobileCLIP2-S2 and PE-Core, in one canonical form.

Both towers are the same network: token embedding plus a learned position table, pre-norm residual blocks
(fused ``in_proj`` attention over heads of contiguous channels, GELU MLP), a final layer norm, the row at the
end-of-text token (the largest id, ``argmax``) and a bias-free projection. They differ in numbers (width,
depth, causal or not, a fixed or a variable length), which the ``spec`` of the manifest records. The
converters rename each source's tensors to PE's own names (``transformer.resblocks.N.attn.in_proj_weight``
and the like), so one reader in the engine serves both.

``forward`` runs the written tensors with torch's functional ops (no source class), the file-level check of
the converters. Tokenizing stays where the product keeps it: Python callers send ids
(``src/services/clip_text_encoder.py``, ``src/clients/pe_text_backends.py``).

Docs read: ml-mobileclip 0.1.0 (``mobileclip/text_encoder.py``, ``modules/common/transformer.py``);
perception_models at 3e352cc (``core/vision_encoder/pe.py`` ``TextTransformer``, ``ResidualAttentionBlock``);
PyTorch ``F.scaled_dot_product_attention``, ``nn.MultiheadAttention`` (``in_proj_weight`` layout).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from safetensors import safe_open

from weights import common, reference


if TYPE_CHECKING:
    from pathlib import Path


ARCHITECTURE = 'clip_text'


def expected_shapes(spec: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Every tensor of the converted tower, by the canonical (PE) names."""
    w, ctx = spec['width'], spec['context_length']
    hidden = int(w * spec['mlp_ratio'])
    out: dict[str, tuple[int, ...]] = {
        'token_embedding.weight': (spec['vocab_size'], w),
        'positional_embedding': (ctx, w),
    }
    for i in range(spec['layers']):
        p = f'transformer.resblocks.{i}'
        out |= {
            f'{p}.ln_1.weight': (w,),
            f'{p}.ln_1.bias': (w,),
            f'{p}.attn.in_proj_weight': (3 * w, w),
            f'{p}.attn.in_proj_bias': (3 * w,),
            f'{p}.attn.out_proj.weight': (w, w),
            f'{p}.attn.out_proj.bias': (w,),
            f'{p}.ln_2.weight': (w,),
            f'{p}.ln_2.bias': (w,),
            f'{p}.mlp.c_fc.weight': (hidden, w),
            f'{p}.mlp.c_fc.bias': (hidden,),
            f'{p}.mlp.c_proj.weight': (w, hidden),
            f'{p}.mlp.c_proj.bias': (w,),
        }
    out |= {
        'ln_final.weight': (w,),
        'ln_final.bias': (w,),
        'text_projection': (w, spec['output_dim']),
    }
    return out


def stage_names(spec: dict[str, Any]) -> list[str]:
    """The comparison points, in forward order."""
    return ['embedded', *(f'block.{i}' for i in range(spec['layers'])), 'normed']


def forward(
    spec: dict[str, Any], tensors: dict[str, np.ndarray], ids: np.ndarray
) -> dict[str, Any]:
    """One row of token ids (``int64 [T]``) through the converted tower.

    Returns each stage (``[T, width]``), ``pooled`` (``[output_dim]``) and the L2-normalised ``embedding``.
    """
    import torch
    import torch.nn.functional as f

    t = {k: torch.from_numpy(v).double() for k, v in tensors.items()}
    length = len(ids)
    if length > spec['context_length'] or (
        spec['fixed_length'] and length != spec['context_length']
    ):
        raise common.ConversionError(
            f'{length} ids for a context of {spec["context_length"]}'
            f'{" (fixed length)" if spec["fixed_length"] else ""}'
        )
    w, heads = spec['width'], spec['heads']
    eps = spec['ln_eps']
    idx = torch.from_numpy(ids.astype(np.int64))
    x = t['token_embedding.weight'][idx] + t['positional_embedding'][:length]
    out: dict[str, Any] = {'embedded': x.numpy().astype(np.float32)}
    for i in range(spec['layers']):
        p = f'transformer.resblocks.{i}'
        h = f.layer_norm(x, (w,), t[f'{p}.ln_1.weight'], t[f'{p}.ln_1.bias'], eps)
        qkv = f.linear(h, t[f'{p}.attn.in_proj_weight'], t[f'{p}.attn.in_proj_bias'])
        q, k, v = (
            qkv.reshape(length, 3, heads, w // heads).permute(1, 2, 0, 3).unbind(0)
        )  # each [heads, T, head_dim]
        ctx = f.scaled_dot_product_attention(q, k, v, is_causal=spec['causal'])
        ctx = ctx.transpose(0, 1).reshape(length, w)
        x = x + f.linear(ctx, t[f'{p}.attn.out_proj.weight'], t[f'{p}.attn.out_proj.bias'])
        h = f.layer_norm(x, (w,), t[f'{p}.ln_2.weight'], t[f'{p}.ln_2.bias'], eps)
        h = f.gelu(f.linear(h, t[f'{p}.mlp.c_fc.weight'], t[f'{p}.mlp.c_fc.bias']))
        x = x + f.linear(h, t[f'{p}.mlp.c_proj.weight'], t[f'{p}.mlp.c_proj.bias'])
        out[f'block.{i}'] = x.numpy().astype(np.float32)
    x = f.layer_norm(x, (w,), t['ln_final.weight'], t['ln_final.bias'], eps)
    out['normed'] = x.numpy().astype(np.float32)
    pooled = x[int(idx.argmax())] @ t['text_projection']
    out['pooled'] = pooled.numpy().astype(np.float32)
    out['embedding'] = f.normalize(pooled, dim=-1).numpy().astype(np.float32)
    return out


def synthetic_ids(spec: dict[str, Any], seed: int, count: int = 2) -> list[np.ndarray]:
    """``count`` rows of ids for the numeric comparison: a start id, random words, the end id (the largest
    id, which the pooling finds), then zero padding, each of a different length."""
    rng = np.random.default_rng(seed)
    ctx, vocab = spec['context_length'], spec['vocab_size']
    rows = []
    for n in range(count):
        row = np.zeros(ctx, dtype=np.int64)
        words = int(rng.integers(3, max(4, ctx // 2))) + n
        words = min(words, ctx - 2)
        row[0] = vocab - 2
        row[1 : 1 + words] = rng.integers(1, vocab - 2, words)
        row[1 + words] = vocab - 1
        rows.append(row)
    return rows if spec['fixed_length'] else [r[: int(r.argmax()) + 1] for r in rows]


# ------------------------------------------------------------------------------- convert and verify


@dataclass(frozen=True)
class TextLoaded:
    """A text tower read from its source: what to write and how to run the source for the comparison."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    scale: str
    stages: Callable[[np.ndarray], dict[str, np.ndarray]]  # the source model on one row of ids


def f32(value: Any) -> np.ndarray:
    """A torch tensor as a contiguous FP32 array."""
    return np.ascontiguousarray(value.detach().cpu().numpy(), dtype=np.float32)


def model_spec(src: TextLoaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the architecture the source defines (never from the file)."""
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=ARCHITECTURE,
        scale=src.scale,
        input_shape=(src.spec['context_length'],),
        class_names=(),
        num_classes=0,
        tensor_shapes=expected_shapes(src.spec),
        spec=src.spec,
    )


def convert(
    src: TextLoaded,
    out_dir: Path,
    name: str,
    converter: str,
    tools: dict[str, str],
    version: int = 1,
) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    entry = common.ConverterEntry(name=converter, version='1', tools=tools)
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, entry
    )


def verify(
    folder: Path, src: TextLoaded, name: str, version: int, rtol: float = reference.RTOL
) -> common.ModelManifest:
    """Structure, then the file's forward against the source model on two id rows, stage by stage."""
    spec = model_spec(src, name, version)
    if common.structure_problems(folder, spec):
        return common.verify_model(folder, spec, module_errors={}, output_errors={}, rtol=rtol)
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for n, ids in enumerate(synthetic_ids(src.spec, seed=7)):
        mine = forward(src.spec, tensors, ids)
        ref = src.stages(ids)
        for key in [*stage_names(src.spec), 'pooled']:
            tag = f'row{n}.{key}'
            modules[tag] = reference.relative_error(ref[key], mine[key])
        outputs[f'row{n}.embedding'] = reference.relative_error(ref['embedding'], mine['embedding'])
    return common.verify_model(
        folder, spec, module_errors=modules, output_errors=outputs, rtol=rtol
    )
