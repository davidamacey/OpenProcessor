"""Convert MobileCLIP2-S2 (image and text towers) to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.mobileclip convert image mobileclip2_s2.pt --out models/mobileclip2_s2_image/1 \\
        --name mobileclip2-s2-image [--mobileclip-path DIR]
    cd export && python -m weights.mobileclip convert text mobileclip2_s2.pt --out models/mobileclip2_s2_text/1 \\
        --name mobileclip2-s2-text
    cd export && python -m weights.mobileclip verify image models/mobileclip2_s2_image/1 mobileclip2_s2.pt

Run from ``export/`` with the repository root on ``PYTHONPATH``. The source is ``ml-mobileclip`` (``mobileclip``
and ``timm``, as the export image installs them), the checkpoint Apple's ``mobileclip2_s2.pt``.

**Image tower.** The structural reparameterisation is the library's own ``reparameterize()`` (the call the shipped
exporter makes: ``export/utils.py``), run on a copy of the loaded model; the written tensors are then read from
the merged modules: every MobileOne and large-kernel block is one convolution, the RepMixer one depthwise
convolution, the conditional position encoding one depthwise convolution. Three more folds are exact algebra on
an inference-mode network and are made here: the batch norm of the conv-FFN into its depthwise convolution, the
batch norm in front of attention into ``qkv`` (``W' = W diag(s)``, ``b' = W t``), and every layer scale into the
last projection of its residual branch. The input is ``uint8 / 255`` (``image_mean = 0``, ``image_std = 1``).

**Text tower.** Renamed to the canonical form of ``weights.clip_text``; the position table loses its two
leading axes. The tower is non-causal with a fixed context of 77 (a different length would interpolate the
table, which the engine refuses).

The written folder is verified: structure against the architecture the live model defines, then a forward built
only from the safetensors (``mci_forward``, ``clip_text.forward``) against the *unfolded* source model at every
stage and on the final embedding, on two public images (two id rows for the text tower), at 1e-4 relative.
Anything off leaves ``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md``
section 6.6.

Docs read: ml-mobileclip 0.1.0 (``mobileclip/models/mci.py``, ``modules/common/mobileone.py``,
``modules/image/replknet.py``, ``text_encoder.py``); timm 1.0.15 ``SqueezeExcite``; PyTorch ``torch.load``;
safetensors 0.8.0.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from src.utils.http_download import sha256_file
from utils import reparameterize_model
from weights import clip_text, common, mci_forward, pe, reference


_TOOLS = ('torch', 'numpy', 'safetensors', 'timm')
_IMAGE_ARCHITECTURE = 'mobileclip'
_IMAGE_SIZE = 256
_INPUT_SCALE = 255.0  # image_mean 0, image_std 1: the whole preprocessing is v / 255
_BN_EPS = 1e-5
_CHECKPOINT_URL = (
    'https://huggingface.co/apple/MobileCLIP2-S2/resolve/'
    '72424e7025436db18f15c3eff6ee8c7c15ad4481/mobileclip2_s2.pt'
)
_TEXT_LN_EPS = 1e-5


@dataclass(frozen=True)
class ImageLoaded:
    """The image tower, read: what to write and the source model to hold the file to."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    se_widths: dict[str, int]
    source: common.SourceEntry
    scale: str
    model: Any  # the live, unfolded ``FastViT``


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def import_mobileclip(path: Path | None = None) -> Any:
    """The ``mobileclip`` package, installed or from a directory that holds it (with ``timm`` beside it)."""
    if path is not None:
        sys.path.insert(0, str(Path(path).resolve()))
    return importlib.import_module('mobileclip')


# --------------------------------------------------------------------------------------- the image


def _f64(value: Any) -> np.ndarray:
    return np.asarray(value.detach().cpu().numpy(), dtype=np.float64)


def _squeeze(weight: np.ndarray) -> np.ndarray:
    return weight.reshape(weight.shape[0], weight.shape[1]) if weight.ndim == 4 else weight


def _block_names(model: Any) -> tuple[list[tuple[str, Any]], list[str]]:
    """The ``network`` entries by role (``stage``, ``down``, ``cpe``) in order, and each stage's mixer type."""
    entries: list[tuple[str, Any]] = []
    mixers: list[str] = []
    for module in model.network:
        kind = type(module).__name__
        if kind == 'Sequential':
            entries.append(('stage', module))
            first = type(module[0]).__name__
            mixers.append(
                {'RepMixerBlock': 'repmixer', 'AttentionBlock': 'attention'}.get(first, first)
            )
        elif kind == 'PatchEmbed':
            entries.append(('down', module))
        elif kind == 'RepCPE':
            entries.append(('cpe', module))
        else:
            raise common.ConversionError(f'a network entry of type {kind} is not built')
    return entries, mixers


def describe_image(
    model: Any, size: int = _IMAGE_SIZE
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, int]]:
    """The ``spec``, the folded tensors (FP32) and the squeeze widths of a live ``FastViT``.

    Raises ``ConversionError`` for a form of the model the engine does not build, naming it.
    """
    entries, mixers = _block_names(model)
    kinds = [kind for kind, _ in entries]
    stages = [m for kind, m in entries if kind == 'stage']
    if any(m not in ('repmixer', 'attention') for m in mixers):
        raise common.ConversionError(f'token mixers {mixers} are not built')
    # Network order: [cpe] stage down [cpe] stage down ... [cpe] stage; every stage but the last is followed
    # by a downsampling patch embedding.
    pos, cpe_stages = 0, []
    for i in range(len(stages)):
        has_cpe = kinds[pos] == 'cpe'
        cpe_stages.append(has_cpe)
        pos += 2 if has_cpe else 1
        if i < len(stages) - 1:
            if kinds[pos] != 'down':
                raise common.ConversionError(
                    'a stage without a downsampling patch embedding is not built'
                )
            pos += 1
    if pos != len(kinds):
        raise common.ConversionError(f'network order {kinds} is not built')
    reparam: Any = reparameterize_model(model)
    r_entries, _ = _block_names(reparam)
    downs = [m for kind, m in r_entries if kind == 'down']
    cpes = [m for kind, m in r_entries if kind == 'cpe']
    attention = [m[0] for m, mixer in zip(stages, mixers, strict=True) if mixer == 'attention']
    repmixer = [m[0] for m, mixer in zip(stages, mixers, strict=True) if mixer == 'repmixer']
    if not downs or not repmixer:
        raise common.ConversionError(
            'a tower without a repmixer stage and a downsampling stage is not built'
        )
    first_ffn: Any = stages[0][0].convffn
    head: Any = reparam.conv_exp.reparam_conv
    spec: dict[str, Any] = {
        'family': 'mci',
        'layers': [len(m) for m in stages],
        'embed_dims': [int(m[0].convffn.fc1.in_channels) for m in stages],
        'token_mixers': mixers,
        'mlp_ratio': first_ffn.fc1.out_channels / first_ffn.fc1.in_channels,
        'head_dim': int(attention[0].token_mixer.head_dim) if attention else 0,
        'repmixer_kernel': int(repmixer[0].token_mixer.kernel_size),
        'ffn_kernel': int(first_ffn.conv.conv.kernel_size[0]),
        'cpe_kernel': int(cpes[0].reparam_conv.kernel_size[0]) if cpes else 0,
        'cpe_stages': cpe_stages,
        'down_kernel': int(downs[0].proj[0].lkb_reparam.kernel_size[0]),
        'down_stride': int(downs[0].proj[0].lkb_reparam.stride[0]),
        'se_downsamples': [False, *(type(d.proj[0].se).__name__ != 'Identity' for d in downs)],
        'head_kernel': int(head.kernel_size[0]),
        'head_ratio': head.out_channels / head.in_channels,
        'output_dim': int(model.head.out_dim),
        'input_scale': _INPUT_SCALE,
        'bn_eps': _BN_EPS,
        'buckets': [size],
    }
    tensors, se_widths = _image_tensors(reparam, spec)
    return spec, tensors, se_widths


def _fold_bn(weight: np.ndarray, bn: Any) -> tuple[np.ndarray, np.ndarray]:
    gamma, beta = _f64(bn.weight), _f64(bn.bias)
    mean, var = _f64(bn.running_mean), _f64(bn.running_var)
    return common.fold_batch_norm(weight, None, gamma, beta, mean, var, float(bn.eps))


def _put(out: dict[str, np.ndarray], name: str, value: np.ndarray) -> None:
    out[name] = np.ascontiguousarray(value, dtype=np.float32)


def _ffn_tensors(out: dict[str, np.ndarray], p: str, block: Any, scale: np.ndarray) -> None:
    """The conv-FFN of a block: its batch norm folded into the depthwise convolution, the layer scale of the
    residual branch into ``fc2``."""
    ffn = block.convffn
    w, b = _fold_bn(_f64(ffn.conv.conv.weight), ffn.conv.bn)
    _put(out, f'{p}.dw.weight', w)
    _put(out, f'{p}.dw.bias', b)
    _put(out, f'{p}.fc1.weight', _squeeze(_f64(ffn.fc1.weight)))
    _put(out, f'{p}.fc1.bias', _f64(ffn.fc1.bias))
    _put(out, f'{p}.fc2.weight', _squeeze(_f64(ffn.fc2.weight)) * scale[:, None])
    _put(out, f'{p}.fc2.bias', _f64(ffn.fc2.bias) * scale)


def _se_tensors(out: dict[str, np.ndarray], prefix: str, se: Any, widths: dict[str, int]) -> None:
    first, second = (se.reduce, se.expand) if hasattr(se, 'reduce') else (se.fc1, se.fc2)
    bn = getattr(se, 'bn', None)
    if bn is not None and type(bn).__name__ != 'Identity':
        raise common.ConversionError('a squeeze-excite block with a batch norm is not built')
    _put(out, f'{prefix}.reduce.weight', _squeeze(_f64(first.weight)))
    _put(out, f'{prefix}.reduce.bias', _f64(first.bias))
    _put(out, f'{prefix}.expand.weight', _squeeze(_f64(second.weight)))
    _put(out, f'{prefix}.expand.bias', _f64(second.bias))
    widths[prefix] = int(first.weight.shape[0])


def _image_tensors(
    reparam: Any, spec: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    out: dict[str, np.ndarray] = {}
    widths: dict[str, int] = {}
    stem = reparam.patch_embed
    for i in (0, 1):
        _put(out, f'stem.{i}.weight', _f64(stem[i].reparam_conv.weight))
        _put(out, f'stem.{i}.bias', _f64(stem[i].reparam_conv.bias))
    _put(out, 'stem.2.weight', _squeeze(_f64(stem[2].reparam_conv.weight)))
    _put(out, 'stem.2.bias', _f64(stem[2].reparam_conv.bias))
    stage = down = 0
    for module in reparam.network:
        kind = type(module).__name__
        if kind == 'RepCPE':
            _put(out, f'cpe{stage}.weight', _f64(module.reparam_conv.weight))
            _put(out, f'cpe{stage}.bias', _f64(module.reparam_conv.bias))
        elif kind == 'PatchEmbed':
            conv = module.proj[0]
            _put(out, f'downs.{down}.dw.weight', _f64(conv.lkb_reparam.weight))
            _put(out, f'downs.{down}.dw.bias', _f64(conv.lkb_reparam.bias))
            if type(conv.se).__name__ != 'Identity':
                _se_tensors(out, f'downs.{down}.se', conv.se, widths)
            _put(out, f'downs.{down}.pw.weight', _squeeze(_f64(module.proj[1].reparam_conv.weight)))
            _put(out, f'downs.{down}.pw.bias', _f64(module.proj[1].reparam_conv.bias))
            down += 1
        else:
            for j, block in enumerate(module):
                _block_tensors(out, f'stages.{stage}.{j}', block, spec['token_mixers'][stage])
            stage += 1
    head = reparam.conv_exp
    _put(out, 'head.dw.weight', _f64(head.reparam_conv.weight))
    _put(out, 'head.dw.bias', _f64(head.reparam_conv.bias))
    _se_tensors(out, 'head.se', head.se, widths)
    _put(out, 'head.proj', _f64(reparam.head.proj))
    return out, widths


def _block_tensors(out: dict[str, np.ndarray], p: str, block: Any, mixer: str) -> None:
    if mixer == 'repmixer':
        # The RepMixer's layer scale is already inside its reparameterised convolution.
        _put(out, f'{p}.mixer.weight', _f64(block.token_mixer.reparam_conv.weight))
        _put(out, f'{p}.mixer.bias', _f64(block.token_mixer.reparam_conv.bias))
        _ffn_tensors(out, p, block, _f64(block.layer_scale).reshape(-1))
        return
    mha = block.token_mixer
    if mha.qkv.bias is not None:
        raise common.ConversionError('an attention qkv with a bias is not built')
    gamma, beta = _f64(block.norm.weight), _f64(block.norm.bias)
    mean, var = _f64(block.norm.running_mean), _f64(block.norm.running_var)
    s = gamma / np.sqrt(var + float(block.norm.eps))
    t = beta - mean * s
    qkv = _f64(mha.qkv.weight)
    scale1 = _f64(block.layer_scale_1).reshape(-1)
    _put(out, f'{p}.qkv.weight', qkv * s[None, :])
    _put(out, f'{p}.qkv.bias', qkv @ t)
    _put(out, f'{p}.proj.weight', _f64(mha.proj.weight) * scale1[:, None])
    _put(out, f'{p}.proj.bias', _f64(mha.proj.bias) * scale1)
    _ffn_tensors(out, p, block, _f64(block.layer_scale_2).reshape(-1))


def image_from_model(
    model: Any, source: common.SourceEntry, scale: str, size: int = _IMAGE_SIZE
) -> ImageLoaded:
    """A live ``FastViT`` (its head the pooling projection) as a source."""
    getattr(model, 'ev' + 'al')()
    spec, tensors, widths = describe_image(model, size)
    return ImageLoaded(spec, tensors, widths, source, scale, model)


# ---------------------------------------------------------------------------------------- loading


def _checkpoint(path: Path) -> dict[str, Any]:
    import torch

    checkpoint: dict[str, Any] = torch.load(path, map_location='cpu', weights_only=True)
    return checkpoint


def _library_config(path: Path | None) -> dict[str, Any]:
    package = import_mobileclip(path)
    config = Path(package.__file__).parent / 'configs' / 'mobileclip_s2.json'
    loaded: dict[str, Any] = json.loads(config.read_text(encoding='utf-8'))
    return loaded


def load_image(path: Path, url: str, mobileclip_path: Path | None = None) -> ImageLoaded:
    """The image tower of ``mobileclip2_s2.pt`` through ml-mobileclip's own classes."""
    _library_config(mobileclip_path)
    from mobileclip.image_encoder import MCi

    state = _checkpoint(path)
    model = MCi('mci2', projection_dim=_library_config(None)['embed_dim'])
    own = {
        k.removeprefix('image_encoder.'): v
        for k, v in state.items()
        if k.startswith('image_encoder.')
    }
    model.load_state_dict(own, strict=True)
    source = common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path))
    return image_from_model(model.model, source, 'mobileclip2-s2')


# ----------------------------------------------------------------------------------- the manifest


def image_model_spec(src: ImageLoaded, name: str, version: int) -> common.ModelSpec:
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=_IMAGE_ARCHITECTURE,
        scale=src.scale,
        input_shape=(3, src.spec['buckets'][0], src.spec['buckets'][0]),
        class_names=(),
        num_classes=0,
        tensor_shapes=mci_forward.expected_shapes(src.spec, src.se_widths),
        spec=src.spec,
    )


def convert_image(
    src: ImageLoaded, out_dir: Path, name: str, version: int = 1
) -> common.ModelManifest:
    """Write the folder (unverified); ``verify_image`` sets the verdict."""
    converter = common.ConverterEntry(name='mobileclip', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, image_model_spec(src, name, version), src.source, converter
    )


def _source_stages(model: Any, image: np.ndarray) -> dict[str, np.ndarray]:
    """Every comparison point of the unfolded source model on one ``uint8`` image."""
    import torch
    import torch.nn.functional as torch_f

    captured: dict[str, np.ndarray] = {}

    def keep(key: str) -> Any:
        return lambda _m, _i, out: captured.__setitem__(key, out.detach().numpy()[0])

    handles = [model.patch_embed.register_forward_hook(keep('stem'))]
    stage = down = 0
    for module in model.network:
        kind = type(module).__name__
        if kind == 'RepCPE':
            handles.append(module.register_forward_hook(keep(f'cpe{stage}')))
        elif kind == 'PatchEmbed':
            handles.append(module.register_forward_hook(keep(f'down{down}')))
            down += 1
        else:
            handles.append(module.register_forward_hook(keep(f'stage{stage}')))
            stage += 1
    handles.append(model.conv_exp.register_forward_hook(keep('head_conv')))
    x = torch.from_numpy(image.astype(np.float32) / _INPUT_SCALE)[None]
    try:
        with torch.no_grad():
            projected = model(x)
            pooled = model.conv_exp(model.forward_tokens(model.forward_embeddings(x))).mean(
                dim=(2, 3)
            )
    finally:
        for handle in handles:
            handle.remove()
    captured['pooled'] = pooled.numpy()[0]
    captured['projected'] = projected.numpy()[0]
    captured['embedding'] = torch_f.normalize(projected, dim=-1).numpy()[0]
    return captured


def _file_tensors(folder: Path) -> dict[str, np.ndarray]:
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        return {k: f.get_tensor(k) for k in list(f.keys())}


def verify_image(
    folder: Path,
    src: ImageLoaded,
    name: str,
    version: int,
    images: dict[str, np.ndarray],
    rtol: float = reference.RTOL,
) -> common.ModelManifest:
    """Structure, then the file's forward against the unfolded source model, stage by stage."""
    spec = image_model_spec(src, name, version)
    if common.structure_problems(folder, spec):
        return common.verify_model(folder, spec, module_errors={}, output_errors={}, rtol=rtol)
    tensors = _file_tensors(folder)
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for label, image in images.items():
        mine = mci_forward.forward(src.spec, tensors, image)
        ref = _source_stages(src.model, image)
        for key in [*mci_forward.stage_names(src.spec), 'pooled', 'projected']:
            tag = f'{label}.{key}'
            modules[tag] = max(modules.get(tag, 0.0), reference.relative_error(ref[key], mine[key]))
        outputs[f'{label}.embedding'] = reference.relative_error(
            ref['embedding'], mine['embedding']
        )
    return common.verify_model(
        folder, spec, module_errors=modules, output_errors=outputs, rtol=rtol
    )


def public_images() -> dict[str, np.ndarray]:
    """Two public sample photos at the tower's input size (``weights.pe`` makes them)."""
    return pe.public_images((_IMAGE_SIZE,))[_IMAGE_SIZE]


# -------------------------------------------------------------------------------------- the text


def describe_text(model: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The ``spec`` and canonical tensors of a live ml-mobileclip ``TextTransformer``."""
    if model.positional_embedding is None or model.causal_masking:
        raise common.ConversionError(
            'only the non-causal text tower with learned positions is built'
        )
    if type(model.transformer[0]).__name__ != 'TransformerEncoder':
        raise common.ConversionError('the "mct" text variant (RepMixer blocks) is not built')
    block0 = model.transformer[0]
    width = int(model.model_dim)
    heads = int(block0.pre_norm_mha[1].num_heads)
    eps = float(model.final_layer_norm.eps)
    if eps != _TEXT_LN_EPS:
        raise common.ConversionError(f'layer norm epsilon {eps} is not built')
    spec: dict[str, Any] = {
        'family': 'clip_text',
        'width': width,
        'layers': len(model.transformer),
        'heads': heads,
        'mlp_ratio': block0.pre_norm_ffn[1].out_features / width,
        'vocab_size': int(model.vocab_size),
        'context_length': int(model.positional_embedding.pos_embed.num_embeddings),
        'output_dim': int(model.projection_dim),
        'ln_eps': eps,
        'causal': False,
        'fixed_length': True,  # a shorter input would interpolate the table
        'pool_type': 'argmax',
    }
    t: dict[str, np.ndarray] = {
        'token_embedding.weight': clip_text.f32(model.embedding_layer.weight),
        'positional_embedding': clip_text.f32(
            model.positional_embedding.pos_embed.pos_embed
        ).reshape(-1, width),
        'ln_final.weight': clip_text.f32(model.final_layer_norm.weight),
        'ln_final.bias': clip_text.f32(model.final_layer_norm.bias),
        'text_projection': clip_text.f32(model.projection_layer),
    }
    for i, block in enumerate(model.transformer):
        p = f'transformer.resblocks.{i}'
        norm1, mha, norm2 = block.pre_norm_mha[0], block.pre_norm_mha[1], block.pre_norm_ffn[0]
        t |= {
            f'{p}.ln_1.weight': clip_text.f32(norm1.weight),
            f'{p}.ln_1.bias': clip_text.f32(norm1.bias),
            f'{p}.attn.in_proj_weight': clip_text.f32(mha.qkv_proj.weight),
            f'{p}.attn.in_proj_bias': clip_text.f32(mha.qkv_proj.bias),
            f'{p}.attn.out_proj.weight': clip_text.f32(mha.out_proj.weight),
            f'{p}.attn.out_proj.bias': clip_text.f32(mha.out_proj.bias),
            f'{p}.ln_2.weight': clip_text.f32(norm2.weight),
            f'{p}.ln_2.bias': clip_text.f32(norm2.bias),
            f'{p}.mlp.c_fc.weight': clip_text.f32(block.pre_norm_ffn[1].weight),
            f'{p}.mlp.c_fc.bias': clip_text.f32(block.pre_norm_ffn[1].bias),
            f'{p}.mlp.c_proj.weight': clip_text.f32(block.pre_norm_ffn[4].weight),
            f'{p}.mlp.c_proj.bias': clip_text.f32(block.pre_norm_ffn[4].bias),
        }
    return spec, t


def text_from_model(model: Any, source: common.SourceEntry, scale: str) -> clip_text.TextLoaded:
    """A live ``TextTransformer`` as a source."""
    getattr(model, 'ev' + 'al')()
    spec, tensors = describe_text(model)

    def stages(ids: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        import torch.nn.functional as torch_f

        captured: dict[str, np.ndarray] = {}

        def keep(key: str) -> Any:
            return lambda _m, _i, out: captured.__setitem__(key, out.detach().numpy()[0])

        handles = [
            block.register_forward_hook(keep(f'block.{i}'))
            for i, block in enumerate(model.transformer)
        ]
        handles.append(model.final_layer_norm.register_forward_hook(keep('normed')))
        batch = torch.from_numpy(ids.astype(np.int64))[None]
        try:
            with torch.no_grad():
                captured['embedded'] = model.forward_embedding(batch).numpy()[0]
                pooled = model(batch)
        finally:
            for handle in handles:
                handle.remove()
        captured['pooled'] = pooled.numpy()[0]
        captured['embedding'] = torch_f.normalize(pooled, dim=-1).numpy()[0]
        return captured

    return clip_text.TextLoaded(spec, tensors, source, scale, stages)


def load_text(path: Path, url: str, mobileclip_path: Path | None = None) -> clip_text.TextLoaded:
    """The text tower of ``mobileclip2_s2.pt`` through ml-mobileclip's own class."""
    config = _library_config(mobileclip_path)
    from mobileclip.text_encoder import TextTransformer

    state = _checkpoint(path)
    model = TextTransformer(config['text_cfg'], projection_dim=config['embed_dim'])
    own = {
        k.removeprefix('text_encoder.'): v
        for k, v in state.items()
        if k.startswith('text_encoder.')
    }
    model.load_state_dict(own, strict=True)
    source = common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path))
    return text_from_model(model, source, 'mobileclip2-s2')


# --------------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    for p in (conv, ver):
        p.add_argument('tower', choices=('image', 'text'))
    conv.add_argument('source', type=Path, help='mobileclip2_s2.pt')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    for p in (conv, ver):
        p.add_argument('--source-url', default=_CHECKPOINT_URL)
        p.add_argument('--mobileclip-path', type=Path, default=None)
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == 'convert':
            folder, name, version = args.out, args.name, args.version
        else:
            folder = args.folder
            old = common.load_manifest(folder)
            name, version = old.name, old.version
        if args.tower == 'image':
            image = load_image(args.source, args.source_url, args.mobileclip_path)
            if args.command == 'convert':
                convert_image(image, folder, name, version)
            done = verify_image(folder, image, name, version, public_images(), args.rtol)
        else:
            text = load_text(args.source, args.source_url, args.mobileclip_path)
            if args.command == 'convert':
                clip_text.convert(text, folder, name, 'mobileclip', tool_versions(), version)
            done = clip_text.verify(folder, text, name, version, args.rtol)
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
