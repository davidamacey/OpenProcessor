"""Put the verified weights of the model repository in place: the installer's model step.

The frame engine serves every model itself from ``<repository>/<name>/<version>/model.safetensors``
plus ``model.json`` (plan 6.4), so an install fetches those two files per model and builds nothing.
They come from the published asset set (``scripts/release/publish_onnx_assets.py``; source order of
``export/onnx_assets.py``): the set's ``manifest.json`` names each model's pair and its two SHA-256
values, the pair is checked against them and against each other, and ``model.json`` must carry a
passing verification (``export.weights.common.require_loadable``, the engine's own rule). Nothing is
written to the repository until the pair is whole, and a pair that is already there and loadable is
kept.

    python /app/export/install_weights.py --models-dir /app/models yolov11_small_trt_end2end ...

Exit 0: every named model is in place. Exit 1: a pair failed a check (nothing kept). Exit 3: the set
does not carry a model (the message holds ``ONNX assets unavailable``, which the installer reads as
"skip the group, not a fault").
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import onnx_assets
from weights import common


if TYPE_CHECKING:
    from collections.abc import Sequence

MANIFEST = 'manifest.json'
VERSION_DIR = '1'

#: The repository model -> the published asset that carries its weights. One asset serves every
#: model of the same weights (the uint8 face and recogniser models read the same weights).
ASSET_OF: dict[str, str] = {
    'yolov11_small_trt_end2end': 'yolov11_small_end2end',
    'scrfd_10g_bnkps': 'scrfd_10g_bnkps',
    'scrfd_10g_bnkps_uint8': 'scrfd_10g_bnkps',
    'arcface_w600k_r50': 'arcface_w600k_r50',
    'arcface_w600k_r50_uint8': 'arcface_w600k_r50',
    'paddleocr_det_trt_uint8': 'ppocrv6_det_medium',
    'paddleocr_rec_trt_uint8': 'ppocrv6_rec_medium',
    'pe_image_encoder': 'pe_image_encoder',
    'pe_crop_encoder': 'pe_crop_encoder',
    'pe_text_encoder': 'pe_text_encoder',
    'identity_text_detector': 'identity_text_detector',
}


class InstallError(RuntimeError):
    """A pair failed a check; nothing was kept."""


def _manifest_entry(manifest: dict[str, object], asset: str) -> dict[str, str]:
    models = manifest.get('models')
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict) and entry.get('name') == asset:
                weights = entry.get('weights')
                if isinstance(weights, dict):
                    return {str(k): str(v) for k, v in weights.items()}
    raise onnx_assets.AssetUnavailableError(
        f'ONNX assets unavailable: the asset set carries no weights pair for {asset} '
        '(the release has not published it)'
    )


def _is_loadable(folder: Path) -> bool:
    try:
        common.require_loadable(folder)
    except (common.VerificationError, OSError, ValueError):
        return False
    return True


def install_model(model: str, models_dir: Path, manifest: dict[str, object], source: str) -> str:
    """Place the pair of ``model``; returns what happened (``kept`` or ``installed``)."""
    asset = ASSET_OF.get(model)
    if asset is None:
        raise onnx_assets.AssetUnavailableError(
            f'ONNX assets unavailable: {model} has no published weights pair'
        )
    target = models_dir / model / VERSION_DIR
    if _is_loadable(target):
        return 'kept'
    pair = _manifest_entry(manifest, asset)
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=f'.{model}.') as scratch:
        stage = Path(scratch)
        onnx_assets.fetch(
            pair['manifest_file'],
            stage / common.MANIFEST_FILE,
            pair['manifest_sha256'],
            source=source,
        )
        onnx_assets.fetch(pair['file'], stage / common.MODEL_FILE, pair['sha256'], source=source)
        try:
            common.require_loadable(stage)
        except common.VerificationError as exc:
            raise InstallError(f'{model}: {exc}') from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(stage), target)
    return 'installed'


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    parser.add_argument('models', nargs='+', help='repository model names')
    parser.add_argument('--models-dir', type=Path, required=True)
    parser.add_argument(
        '--source', help='asset set (default: OP_ONNX_ASSET_SOURCE, else the release)'
    )
    args = parser.parse_args(argv)
    source = onnx_assets.resolve_source(args.source)
    try:
        with tempfile.TemporaryDirectory() as scratch:
            index = onnx_assets.fetch_index(MANIFEST, Path(scratch) / MANIFEST, source=source)
            manifest = json.loads(index.read_text(encoding='utf-8'))
        for model in args.models:
            print(f'{model}: {install_model(model, args.models_dir, manifest, source)}')
    except onnx_assets.AssetUnavailableError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 3
    except (InstallError, onnx_assets.AssetError, common.VerificationError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
