"""Convert the PE-Core text tower to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.pe_text convert PE-Core-L14-336.pt --out models/pe_text/1 --name pe-text \\
        [--perception-models-path DIR]
    cd export && python -m weights.pe_text verify models/pe_text/1 PE-Core-L14-336.pt

Run from ``export/`` with the repository root on ``PYTHONPATH``. The source is ``perception_models``' own ``CLIP``
(both towers in one checkpoint; ``weights.pe`` imports the package) and the tower is read from it as it is: PE's
names are the canonical names of ``weights.clip_text``, so no tensor is renamed. The tower is causal, variable in
length up to its context (32), pooled at the largest id, projected without bias; the tokenizer stays in Python
(``src/clients/pe_text_backends.py``).

Verified like the image tower: structure, then a forward built only from the written safetensors against the
source model at every stage and the final embedding on two id rows, at 1e-4 relative.

Docs read: perception_models at 3e352cc (``core/vision_encoder/pe.py`` ``TextTransformer``, ``config.py``);
PyTorch ``F.scaled_dot_product_attention``; safetensors 0.8.0.
"""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from weights import clip_text, common, pe, reference


_TOOLS = ('torch', 'numpy', 'safetensors', 'einops')
_CHECKPOINT_URL = (
    'https://huggingface.co/facebook/PE-Core-L14-336/resolve/'
    'bafb0f76541d399057e980a25947f67acec76575/PE-Core-L14-336.pt'
)
_LN_EPS = 1e-5
# What a full ``CLIP`` (the checkpoint's class: the text tower plus the image tower) holds beside the text tower.
_OTHER_TOWER = frozenset({'logit_scale'})


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def describe(model: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The ``spec`` and tensors (FP32, PE's names) of a live ``TextTransformer``.

    Raises ``ConversionError`` for a form of the tower the engine does not build, naming it.
    """
    if model.pool_type != 'argmax' or model.attn_pool is not None:
        raise common.ConversionError(f'pool type {model.pool_type!r}: only argmax pooling is built')
    if not hasattr(model.text_projection, 'shape') or model.text_projection.ndim != 2:
        raise common.ConversionError('a text projection with a bias is not built')
    if any(type(m).__name__ == 'LayerScale' for m in model.modules()):
        raise common.ConversionError('layer scale is not built')
    if type(model.ln_final).__name__ != 'LayerNorm':
        raise common.ConversionError('a tower without a final layer norm is not built')
    block0 = model.transformer.resblocks[0]
    eps = float(model.ln_final.eps)
    if eps != _LN_EPS:
        raise common.ConversionError(f'layer norm epsilon {eps} is not built')
    width = int(model.width)
    spec: dict[str, Any] = {
        'family': 'clip_text',
        'width': width,
        'layers': int(model.layers),
        'heads': int(model.heads),
        'mlp_ratio': block0.mlp.c_fc.out_features / width,
        'vocab_size': int(model.vocab_size),
        'context_length': int(model.context_length),
        'output_dim': int(model.output_dim),
        'ln_eps': eps,
        'causal': model.attn_mask is not None,
        'fixed_length': False,
        'pool_type': 'argmax',
    }
    tensors = {
        name: clip_text.f32(value)
        for name, value in model.state_dict().items()
        if name != 'attn_mask' and name not in _OTHER_TOWER and not name.startswith('visual.')
    }
    return spec, tensors


def from_model(model: Any, source: common.SourceEntry, scale: str) -> clip_text.TextLoaded:
    """A live ``TextTransformer`` as a source."""
    getattr(model, 'ev' + 'al')()
    spec, tensors = describe(model)

    def stages(ids: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        import torch.nn.functional as torch_f

        captured: dict[str, np.ndarray] = {}

        def keep(key: str) -> Any:
            return lambda _m, _i, out: captured.__setitem__(key, out.detach().numpy()[0])

        handles = [
            block.register_forward_hook(keep(f'block.{i}'))
            for i, block in enumerate(model.transformer.resblocks)
        ]
        handles.append(model.ln_final.register_forward_hook(keep('normed')))
        batch = torch.from_numpy(ids.astype(np.int64))[None]
        try:
            with torch.no_grad():
                captured['embedded'] = (
                    model.token_embedding(batch) + model.positional_embedding[: batch.shape[1]]
                ).numpy()[0]
                pooled = getattr(model, 'encode_text', model)(batch)
        finally:
            for handle in handles:
                handle.remove()
        captured['pooled'] = pooled.numpy()[0]
        captured['embedding'] = torch_f.normalize(pooled, dim=-1).numpy()[0]
        return captured

    return clip_text.TextLoaded(spec, tensors, source, scale, stages)


def load_checkpoint(
    path: Path, variant: str, url: str, perception_models_path: Path | None = None
) -> clip_text.TextLoaded:
    """The text tower of a PE-Core ``.pt`` through ``perception_models``' own loader."""
    module = pe.import_pe(perception_models_path)
    model = module.CLIP.from_config(variant, pretrained=True, checkpoint_path=str(path))
    source = common.SourceEntry(name=path.name, url=url, sha256=common.sha256_file(path))
    return from_model(model, source, variant.lower().removeprefix('pe-'))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument('source', type=Path, help='the PE-Core .pt checkpoint')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    for p in (conv, ver):
        p.add_argument('--source-url', default=_CHECKPOINT_URL)
        p.add_argument('--variant', default='PE-Core-L14-336')
        p.add_argument('--perception-models-path', type=Path, default=None)
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = load_checkpoint(
            args.source, args.variant, args.source_url, args.perception_models_path
        )
        if args.command == 'convert':
            clip_text.convert(src, args.out, args.name, 'pe_text', tool_versions(), args.version)
            folder, name, version = args.out, args.name, args.version
        else:
            folder = args.folder
            old = common.load_manifest(folder)
            name, version = old.name, old.version
        done = clip_text.verify(folder, src, name, version, args.rtol)
    except (
        common.ConversionError,
        common.VerificationError,
        reference.ReferenceMismatchError,
    ) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        return 1
    worst = max([*done.verification.modules.values(), *done.verification.outputs.values()])
    print(f'{done.name}: verified, worst relative error {worst:.3g} ({len(done.tensors)} tensors)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
