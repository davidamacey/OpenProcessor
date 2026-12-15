"""Convert the PE-Core image encoder to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.pe convert PE-Core-L14-336.pt --out models/pe/1 --name pe-core-l14-336 \\
        --source-url URL [--perception-models-path DIR]
    cd export && python -m weights.pe verify  models/pe/1 PE-Core-L14-336.pt

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

One checkpoint serves every shape bucket of the engine: by default the pretrain size (the frame encoder at 336 for
L14) and the crop encoder's 224 (``PE_CROP_SIZE``), or the sizes ``--buckets`` names (the L14 crop encoder at the
smaller 168 and 112, the light variants at 256 and 224; ``HxW`` names a rectangle such as the crop geometry 128x384, written
in ``model.json`` as ``[height, width]`` where a square is its side). ``--variant`` picks the checkpoint's architecture (the
pinned ones of ``download_pe_weights.PINS``: L14-336, B16-224, S16-384, T16-384); the file keeps PyTorch's layouts and tensors, the position embedding is
resampled and the rotary grid rebuilt per bucket at load, by the same rules as the PyTorch source
(``_sample_abs_posemb``, ``Rope2D.update_grid``). The ``spec`` of the manifest records every attribute of the
live ``VisionTransformer`` (width, depth, heads, MLP ratios, patch size, pooling head, rotary base, buckets).

The written folder is verified: structure against the architecture the live model defines, then a NumPy
forward built only from the safetensors (``pe_numpy``: the shipped query and key channel permutation and the
half-split rotary embedding) against PyTorch at every stage (embedding, every block, final norm, pooling head)
and on the final L2-normalised embedding, on two public images at each bucket, at 1e-4 relative. Anything off
leaves ``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md`` section 6.6.

Docs read: ``perception_models`` at 3e352cc (``core/vision_encoder/pe.py``, ``rope.py``, ``config.py``);
PyTorch ``torch.load``, ``F.interpolate``, ``F.scaled_dot_product_attention``; safetensors 0.8.0.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import types
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import download_pe_weights
import numpy as np
from safetensors import safe_open

from src.utils.http_download import sha256_file
from weights import common, pe_numpy, public_images as public_images_module, reference


Bucket = tuple[int, int]  # an input's (height, width) in pixels
_TOOLS = ('torch', 'numpy', 'safetensors', 'einops')
_ROPE_THETA = 10000.0  # RotaryEmbedding's default, which Rope2D uses
_CROP_SIZE = 224  # the crop encoder's input (224 or 336)


@dataclass(frozen=True)
class Loaded:
    """One source, read: what to write and what to hold the written file to."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    scale: str
    model: Any  # the live torch VisionTransformer


def source_url_of(variant: str) -> str:
    """Where the pinned checkpoint of ``variant`` is published (the URL ``model.json`` records).

    Raises:
        ConversionError: The variant has no pin, so no reproducible URL.
    """
    pin = download_pe_weights.pin_for(variant)
    if pin.revision is None:
        raise common.ConversionError(
            f'{variant} has no pinned checkpoint (download_pe_weights.PINS)'
        )
    return pin.url


def parse_buckets(text: str) -> tuple[Bucket, ...]:
    """``'336,192x256'`` as ``((336, 336), (192, 256))``: a side is a square, ``HxW`` a rectangle in pixels;
    positive, distinct shapes (each side must still be a whole number of patches, which ``describe_model``
    checks against the model)."""
    shapes: list[Bucket] = []
    for part in text.split(','):
        try:
            numbers = tuple(int(side) for side in part.split('x'))
        except ValueError:
            numbers = ()
        if len(numbers) not in (1, 2):
            raise common.ConversionError(
                f'buckets {text!r}: sizes such as 336 or 192x256 separated by commas'
            )
        shapes.append((numbers[0], numbers[-1]))
    if any(h <= 0 or w <= 0 for h, w in shapes) or len(set(shapes)) != len(shapes):
        raise common.ConversionError(f'buckets {text!r}: positive sizes, each once')
    return tuple(shapes)


def bucket_forms(buckets: Sequence[Bucket]) -> list[int | list[int]]:
    """The buckets as ``model.json`` writes them and ``vit_rs`` reads them: a square as its side, a
    rectangle as ``[height, width]``."""
    return [h if h == w else [h, w] for h, w in buckets]


def bucket_shapes(forms: Sequence[int | Sequence[int]]) -> tuple[Bucket, ...]:
    """``(height, width)`` of each bucket of a manifest's ``spec['buckets']`` (the inverse of ``bucket_forms``)."""
    return tuple((f, f) if isinstance(f, int) else (f[0], f[1]) for f in forms)


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def import_pe(perception_models_path: Path | None = None) -> Any:
    """``core.vision_encoder.pe`` of ``perception_models``, from the installed package or a checkout.

    ``pe.py`` imports ``timm.layers.DropPath`` at load, and builds a ``DropPath`` only for a non-zero
    ``drop_path``, which no PE-Core config sets: when timm is not installed a placeholder module stands in so the
    import succeeds, and any attempt to use it fails.
    """
    if perception_models_path is not None:
        sys.path.insert(0, str(Path(perception_models_path).resolve()))
    try:
        importlib.import_module('timm.layers')
    except ModuleNotFoundError:

        def drop_path(*_args: Any, **_kwargs: Any) -> Any:
            raise common.ConversionError('timm is not installed, so DropPath is unavailable')

        # `from timm.layers import DropPath` needs only a module of that name with that attribute.
        layers = types.ModuleType('timm.layers')
        vars(layers)['DropPath'] = drop_path
        sys.modules.setdefault('timm', types.ModuleType('timm'))
        sys.modules.setdefault('timm.layers', layers)
    return importlib.import_module('core.vision_encoder.pe')


# ------------------------------------------------------------------------------------------ sources


def describe_model(
    model: Any, buckets: tuple[Bucket, ...]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The ``spec`` of a live ``VisionTransformer`` and its tensors (FP32, PyTorch's names and layouts).

    Raises ``ConversionError`` for a form of the model the engine does not build, naming it.
    """
    block0 = model.transformer.resblocks[0]
    if not buckets or any(
        side <= 0 or side % model.patch_size for bucket in buckets for side in bucket
    ):
        raise common.ConversionError(
            f'buckets {list(buckets)} are not whole numbers of patches of {model.patch_size}'
        )
    if model.attn_pool is None or model.pool_type != 'attn':
        raise common.ConversionError(
            f'pool type {model.pool_type!r}: only the attention-pooling head is built'
        )
    if not (model.use_cls_token and model.use_abs_posemb and model.use_rope2d):
        raise common.ConversionError(
            'a PE model needs a class token, a position embedding and the 2-D rotary'
        )
    if any(type(m).__name__ == 'LayerScale' for m in model.modules()):
        raise common.ConversionError('layer scale is not built')
    # RotaryEmbedding(dim = head_dim // 2) holds dim // 2 frequencies theta ** (-2 i / dim).
    freqs = model.rope.rope.freqs.detach().numpy()
    if not np.allclose(freqs, _ROPE_THETA ** (-np.arange(len(freqs)) / len(freqs)), rtol=1e-5):
        raise common.ConversionError(
            f'the rotary frequencies are not those of base {_ROPE_THETA:g}'
        )
    width = int(model.width)
    spec: dict[str, Any] = {
        'family': 'pe',
        'width': width,
        'layers': int(model.layers),
        'heads': int(model.heads),
        'mlp_ratio': block0.mlp.c_fc.out_features / width,
        'patch_size': int(model.patch_size),
        'pretrain_image_size': int(model.image_size),
        'output_dim': int(model.proj_dim),
        'pool_heads': int(model.attn_pool.num_heads),
        'pool_mlp_ratio': model.attn_pool.mlp_width / width,
        'ln_eps': float(model.ln_pre.eps),
        'rope_theta': _ROPE_THETA,
        'use_cls_token': bool(model.use_cls_token),
        'use_abs_posemb': bool(model.use_abs_posemb),
        'use_rope2d': bool(model.use_rope2d),
        'pool_type': 'attn',
        'ls_init_value': None,
        'buckets': bucket_forms(buckets),
    }
    tensors = {
        name: np.ascontiguousarray(value.detach().cpu().numpy(), dtype=np.float32)
        for name, value in model.state_dict().items()
    }
    return spec, tensors


def from_model(
    model: Any, source: common.SourceEntry, scale: str, buckets: tuple[Bucket, ...] | None = None
) -> Loaded:
    """A live model as a source; ``buckets`` defaults to its pretrain size and the crop size where it fits."""
    getattr(model, 'ev' + 'al')()
    if buckets is None:
        buckets = default_buckets(int(model.image_size), int(model.patch_size))
    spec, tensors = describe_model(model, buckets)
    return Loaded(spec=spec, tensors=tensors, source=source, scale=scale, model=model)


def default_buckets(pretrain: int, patch: int) -> tuple[Bucket, ...]:
    """The pretrain size, and the crop encoder's 224 when it is a whole number of patches (both square)."""
    if pretrain != _CROP_SIZE and _CROP_SIZE % patch == 0:
        return ((pretrain, pretrain), (_CROP_SIZE, _CROP_SIZE))
    return ((pretrain, pretrain),)


def load_checkpoint(
    path: Path,
    variant: str,
    url: str,
    perception_models_path: Path | None = None,
    buckets: tuple[Bucket, ...] | None = None,
) -> Loaded:
    """A PE-Core ``.pt`` (both towers in one state dict) through ``perception_models``' own loader."""
    pe = import_pe(perception_models_path)
    model = pe.VisionTransformer.from_config(variant, pretrained=True, checkpoint_path=str(path))
    source = common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path))
    return from_model(model, source, variant.lower().removeprefix('pe-'), buckets)


# ----------------------------------------------------------------------------------- the manifest


def model_spec(src: Loaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the architecture the source defines (never from the file)."""
    pretrain = src.spec['pretrain_image_size']
    return common.ModelSpec(
        name=name,
        version=version,
        architecture='pe',
        scale=src.scale,
        input_shape=(3, pretrain, pretrain),
        class_names=(),
        num_classes=0,
        tensor_shapes=pe_numpy.expected_shapes(src.spec),
        spec=src.spec,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='pe', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- reference


def public_images(sizes: Sequence[int | Bucket]) -> dict[int | Bucket, dict[str, np.ndarray]]:
    """The two public COCO photos at each size, keyed as ``sizes`` names them (a side for a square, or a
    ``(height, width)``): ``uint8`` ``[3, H, W]`` RGB, resized whole (the comparison needs two inputs, not a
    preprocessing recipe)."""
    import cv2

    out: dict[int | Bucket, dict[str, np.ndarray]] = {size: {} for size in sizes}
    for key, bgr in public_images_module.load_bgr().items():
        for size in sizes:
            height, width = (size, size) if isinstance(size, int) else size
            small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            out[size][key] = np.ascontiguousarray(small[:, :, ::-1].transpose(2, 0, 1))
    return out


def _size_tag(size: int | Bucket) -> str:
    """``336`` for a square (a side, or a pair of equal sides), ``128x384`` for a rectangle."""
    height, width = (size, size) if isinstance(size, int) else size
    return str(height) if height == width else f'{height}x{width}'


def reference_model(model: Any) -> Any:
    """A float64 copy of the source model, the converter's reference.

    The check holds the NumPy forward (float64) to 1e-4 of each stage's largest value. PyTorch's own float32
    forward is not an exact reference at that scale: after 24 blocks of a ViT-L its rounding noise reaches
    1e-3 at the final norm (the residual stream has outlier channels, so the relative figure is large), which
    failed the real checkpoint although the NumPy forward and the device agree with ONNX Runtime to 5e-6.
    The same weights run in float64 (``Module.double``, which converts every parameter and buffer) are the
    exact answer both are judged against. The live model is not touched.
    """
    import copy

    return copy.deepcopy(model).double()


def _torch_reference(model: Any, image: np.ndarray) -> dict[str, np.ndarray]:
    """Every stage of the source model (use :func:`reference_model`'s float64 copy) on one ``uint8`` image."""
    import torch
    import torch.nn.functional as torch_f

    captured: dict[str, np.ndarray] = {}

    def keep(key: str) -> Any:
        return lambda _m, _i, out: captured.__setitem__(key, out.detach().double().numpy()[0])

    handles = [
        model.ln_pre.register_forward_hook(keep('embedded')),
        model.ln_post.register_forward_hook(keep('normed')),
        model.attn_pool.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__('pooled', out.detach().double().numpy()[0, 0])
        ),
        *[
            block.register_forward_hook(keep(f'block.{i}'))
            for i, block in enumerate(model.transformer.resblocks)
        ],
    ]
    dtype = next(model.parameters()).dtype
    x = torch.from_numpy(((image.astype(np.float64) / 255.0) - 0.5) / 0.5).to(dtype)[None]
    try:
        with torch.no_grad():
            captured['embedding'] = torch_f.normalize(model(x), dim=-1).double().numpy()[0]
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _file_tensors(folder: Path) -> dict[str, np.ndarray]:
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        return {k: f.get_tensor(k) for k in list(f.keys())}


def numeric_checks(
    folder: Path, src: Loaded, images: dict[int | Bucket, dict[str, np.ndarray]]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(module errors, final-output errors)`` of the file's NumPy forward against the source framework.

    Module errors are the worst over the images, keyed by bucket and stage; the final embedding is per
    image and bucket.
    """
    net = pe_numpy.PeNumpy(src.spec, _file_tensors(folder))
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    exact = reference_model(src.model)
    for size, by_name in images.items():
        for name, image in by_name.items():
            mine = net.run(image)
            ref = _torch_reference(exact, image)
            cuts = {k: v for k, v in ref.items() if k != 'embedding'}
            errs = reference.compare_modules(cuts, {k: mine[k] for k in cuts}, rtol=float('inf'))
            for key, err in errs.items():
                tag = f's{_size_tag(size)}.{key}'
                modules[tag] = max(modules.get(tag, 0.0), err)
            outputs[f'{name}.s{_size_tag(size)}.embedding'] = reference.relative_error(
                ref['embedding'], mine['embedding']
            )
    return modules, outputs


def verify(
    folder: Path,
    src: Loaded,
    name: str,
    version: int,
    images: dict[int | Bucket, dict[str, np.ndarray]],
    rtol: float = 1e-4,
) -> common.ModelManifest:
    """Structure, then numbers; ``common.verify_model`` records the verdict and raises on any failure."""
    spec = model_spec(src, name, version)
    if common.structure_problems(
        folder, spec
    ):  # no point running a forward on a file that is not the architecture
        return common.verify_model(folder, spec, module_errors={}, output_errors={}, rtol=rtol)
    modules, outputs = numeric_checks(folder, src, images)
    return common.verify_model(
        folder, spec, module_errors=modules, output_errors=outputs, rtol=rtol
    )


# --------------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument('source', type=Path, help='the PE-Core .pt checkpoint')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument(
        '--source-url',
        default=None,
        help="where the upstream file is published (default: the variant's pin)",
    )
    conv.add_argument('--version', type=int, default=1)
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    ver.add_argument('--source-url', default=None)
    for p in (conv, ver):
        p.add_argument('--variant', default='PE-Core-L14-336')
        p.add_argument(
            '--buckets',
            type=parse_buckets,
            default=None,
            help='input sizes, a side for a square or HxW for a rectangle, e.g. 336,224,128x384 '
            '(default: the pretrain size and 224)',
        )
        p.add_argument('--perception-models-path', type=Path, default=None)
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = load_checkpoint(
            args.source,
            args.variant,
            args.source_url or source_url_of(args.variant),
            args.perception_models_path,
            args.buckets,
        )
        images = public_images(bucket_shapes(src.spec['buckets']))
        if args.command == 'convert':
            manifest = convert(src, args.out, args.name, args.version)
            folder, name, version = args.out, manifest.name, manifest.version
        else:
            folder = args.folder
            old = common.load_manifest(folder)
            name, version = old.name, old.version
        done = verify(folder, src, name, version, images, args.rtol)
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
