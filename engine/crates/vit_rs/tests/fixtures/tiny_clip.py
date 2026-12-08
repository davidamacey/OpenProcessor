"""Tiny synthetic CLIP-family models for the converter tests and the `vit_rs` fixtures.

Real classes of the source libraries (`mobileclip`'s `FastViT` and `TextTransformer`, `perception_models`'
PE `TextTransformer`) at a small size with random weights, never a real checkpoint. The batch norms get
non-trivial statistics, the layer scales are not 1e-5 and every bias is away from zero, so a fold that dropped
or mis-ordered a term changes the output.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from torch import nn


IMAGE_SIZE = 96
DIMS = (8, 16, 32, 64)
TEXT = {'dim': 64, 'layers': 2, 'heads': 2, 'context': 16, 'vocab': 200, 'out': 48}


def _noise(shape: Any, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=gen)


def randomise(model: nn.Module, seed: int) -> None:
    """Weights that keep the signal alive through the depth, norm statistics away from the identity."""
    gen = torch.Generator().manual_seed(seed)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            c = module.num_features
            module.weight.data = 1.0 + 0.1 * _noise(c, gen)
            module.bias.data = 0.1 * _noise(c, gen)
            module.running_mean = 0.1 * _noise(c, gen)
            module.running_var = 1.0 + 0.2 * _noise(c, gen).abs()
    for name, p in model.named_parameters():
        if '.bn.' in name or name.endswith(('rbr_skip.weight', 'rbr_skip.bias')):
            continue
        if 'layer_scale' in name:
            p.data = 0.5 + 0.2 * _noise(p.shape, gen)
        elif p.ndim == 1:
            p.data = 0.02 * _noise(p.shape, gen)  # small, so the input still decides the embedding
        elif name.endswith('proj') and p.ndim == 2:
            p.data = _noise(p.shape, gen) * p.shape[0] ** -0.5
        elif p.ndim >= 2:
            fan_in = p[0].numel()
            p.data = _noise(p.shape, gen) * (0.7 / fan_in**0.5)


def tiny_image(seed: int = 0) -> Any:
    """A four-stage `FastViT` (repmixer x3, attention) of widths 16..128 with the head's projection."""
    from mobileclip.models import mci
    from mobileclip.modules.image.image_projection import GlobalPool2D

    model = mci.FastViT(
        [1, 1, 2, 1],
        token_mixers=('repmixer', 'repmixer', 'repmixer', 'attention'),
        embed_dims=list(DIMS),
        mlp_ratios=[3, 3, 3, 3],
        downsamples=[True] * 4,
        se_downsamples=[False, False, True, True],
        pos_embs=[None, None, None, partial(mci.RepCPE, spatial_shape=(7, 7))],
        num_classes=1000,
    )
    model.head = GlobalPool2D(DIMS[-1] * 2, 40)
    randomise(model, seed)
    return model.train(False)


def tiny_mobileclip_text(seed: int = 0) -> Any:
    from mobileclip.text_encoder import TextTransformer

    cfg = {
        'context_length': TEXT['context'], 'vocab_size': TEXT['vocab'], 'dim': TEXT['dim'],
        'ffn_multiplier_per_layer': 4.0, 'n_heads_per_layer': TEXT['heads'],
        'n_transformer_layers': TEXT['layers'], 'norm_layer': 'layer_norm_fp32',
        'causal_masking': False, 'model_name': 'base',
    }  # fmt: skip
    model = TextTransformer(cfg, projection_dim=TEXT['out'])
    gen = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if p.ndim == 1:
            p.data = (1.0 if name.endswith('weight') else 0.0) + 0.1 * _noise(p.shape, gen)
        elif name.endswith(('embedding_layer.weight', 'pos_embed')):
            p.data = 0.5 * _noise(p.shape, gen)
        else:
            p.data = (
                _noise(p.shape, gen)
                * p.shape[-2 if p.ndim > 2 else 1 if name.endswith('projection_layer') else -1]
                ** -0.5
            )
    return model.train(False)


def tiny_pe_text(pe_module: Any, seed: int = 0, causal: bool = True) -> Any:
    """PE's own `TextTransformer`, a causal tower of variable length."""
    model = pe_module.TextTransformer(
        context_length=TEXT['context'], vocab_size=TEXT['vocab'], width=TEXT['dim'],
        heads=TEXT['heads'], layers=TEXT['layers'], output_dim=TEXT['out'],
        no_causal_mask=not causal,
    )  # fmt: skip
    gen = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if p.ndim == 1:
            p.data = (1.0 if 'ln' in name and name.endswith('weight') else 0.0) + 0.1 * _noise(
                p.shape, gen
            )
        elif 'embedding' in name:
            p.data = 0.5 * _noise(p.shape, gen)
        else:
            p.data = _noise(p.shape, gen) * p.shape[0] ** -0.5
    return model.train(False)
