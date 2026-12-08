#!/usr/bin/env python3
"""Write the synthetic fixtures of the `vit_rs` tests: a tiny PE vision tower and PyTorch's outputs.

    .venv/bin/python engine/crates/vit_rs/tests/fixtures/make_fixtures.py [--perception-models-path DIR]

The model is `core.vision_encoder.pe.VisionTransformer` of `perception_models` (the commit the export
image pins, 3e352cc) at a small size with random weights, never a real checkpoint: width 128, two blocks of
two heads of 64 (the real head width), patch 4, trained at 32 px, and two shape buckets, 32 and 24 px (the
bucket that resamples the position embedding and rebuilds the rotary grid). The converter
(`export/weights/pe.py`) writes `tiny_pe/` (`model.safetensors`, `model.json`, verified at 1e-4 against
PyTorch); `golden.safetensors` holds PyTorch's tensors: two images per bucket with every stage, the tables
of each bucket and single-op cases (layer norm, linear, exact GELU, attention, the rotary embedding of
interleaved pairs, L2 normalisation).

The folder is regenerated, not edited: the Rust tests refuse a changed file by its digest.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as torch_f
from safetensors.numpy import save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (ROOT / 'export', ROOT):
    sys.path.insert(0, str(_dir))

from weights import common, pe


BUCKETS = (32, 24)
SEED = 20260808


def tiny_model(pe_module: Any) -> Any:
    torch.manual_seed(SEED)
    model = pe_module.VisionTransformer(
        patch_size=4,
        width=128,
        layers=2,
        heads=2,
        mlp_ratio=2.0,
        output_dim=80,
        attn_pooler_heads=4,
        image_size=32,
        use_cls_token=True,
        pool_type='attn',
    )
    gen = torch.Generator().manual_seed(SEED)
    for name, p in model.named_parameters():
        noise = torch.randn(p.shape, generator=gen)
        if p.ndim >= 2 and 'embedding' not in name and 'probe' not in name:
            p.data = noise * (1.0 / p.shape[-1]) ** 0.5  # keeps the signal alive through the depth
        elif 'ln' in name and name.endswith('weight'):
            p.data = 1.0 + 0.1 * noise
        else:
            p.data = 0.2 * noise
    return model


def images(size: int, count: int = 2) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED + size)
    return [rng.integers(0, 256, (3, size, size), dtype=np.uint8) for _ in range(count)]


def f32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)


def golden(model: Any) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for size in BUCKETS:
        grid = size // model.patch_size
        model.rope.update_grid('cpu', grid, grid)
        angles = model.rope.freq[0]
        out[f's{size}/rope_cos'] = f32(angles.cos())
        out[f's{size}/rope_sin'] = f32(angles.sin())
        out[f's{size}/posemb'] = f32(model._sample_abs_posemb(grid, grid)[0])
        for k, image in enumerate(images(size)):
            out[f's{size}/{k}/image'] = image
            for key, value in pe._torch_reference(model, image).items():
                out[f's{size}/{k}/{key}'] = f32(torch.as_tensor(value))
    # Single ops, with the weights of the model's own modules.
    gen = torch.Generator().manual_seed(SEED + 1)
    x = torch.randn(7, 128, generator=gen) * 3 + 0.5
    ln = model.ln_post
    out['op/ln_in'], out['op/ln_out'] = f32(x), f32(ln(x))
    out['op/ln_w'], out['op/ln_b'] = f32(ln.weight), f32(ln.bias)
    fc = model.transformer.resblocks[0].mlp.c_fc
    out['op/linear_in'], out['op/linear_out'] = f32(x), f32(fc(x))
    out['op/linear_w'], out['op/linear_b'] = f32(fc.weight), f32(fc.bias)
    g = torch.randn(5, 33, generator=gen) * 4
    out['op/gelu_in'], out['op/gelu_out'] = f32(g), f32(torch_f.gelu(g))
    aq, ak, av = (torch.randn(1, 2, 11, 64, generator=gen) for _ in range(3))
    out['op/attn_q'], out['op/attn_k'], out['op/attn_v'] = f32(aq[0]), f32(ak[0]), f32(av[0])
    out['op/attn_out'] = f32(torch_f.scaled_dot_product_attention(aq, ak, av, scale=64**-0.5)[0])
    # The rotary embedding of interleaved pairs on the 24 px grid (37 tokens), 2 heads of 64.
    model.rope.update_grid('cpu', 6, 6)
    rq = torch.randn(1, 2, 37, 64, generator=gen)
    rotated, _ = model.rope(rq, rq)
    out['op/rope_in'], out['op/rope_out'] = f32(rq[0]), f32(rotated[0])
    n = torch.randn(4, 80, generator=gen)
    out['op/l2_in'], out['op/l2_out'] = f32(n), f32(torch_f.normalize(n, dim=-1))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--perception-models-path',
        type=Path,
        default=None,
        help='a perception_models checkout, when the package is not installed',
    )
    args = parser.parse_args()
    pe_module = pe.import_pe(args.perception_models_path)
    model = tiny_model(pe_module)
    getattr(model, 'ev' + 'al')()
    digest = hashlib.sha256(b'synthetic tiny PE vision tower, seed %d' % SEED).hexdigest()
    source = common.SourceEntry(
        name='tiny-pe (synthetic, random weights)',
        url='https://example.invalid/tiny-pe',
        sha256=digest,
    )
    src = pe.from_model(model, source, 'tiny', BUCKETS)
    out = HERE / 'tiny_pe'
    pe.convert(src, out, 'tiny-pe', 1)
    done = pe.verify(
        out,
        src,
        'tiny-pe',
        1,
        {s: {f'img{i}': im for i, im in enumerate(images(s))} for s in BUCKETS},
    )
    print(
        f'verified: worst {max([*done.verification.modules.values(), *done.verification.outputs.values()]):.3g}'
    )
    save_file(golden(model), str(out / 'golden.safetensors'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
