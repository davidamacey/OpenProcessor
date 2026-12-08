#!/usr/bin/env python3
"""Build the ONNX release-asset set of the default models, locally.

Usage:
    scripts/release/publish_onnx_assets.py --source-dir DIR --out DIR [--release X.Y.Z] [--only NAME ...]
    scripts/release/publish_onnx_assets.py --verify DIR [--only NAME ...]

``--source-dir`` has the layout of an install (``pytorch_models/`` and ``models/``, the paths the export
steps of ``scripts/lib/model_setup.sh`` write), plus ``pytorch_models/identity_text_detector/`` with the
detector's ONNX and the ``ATTRIBUTION.csv`` of its training images. ``--out`` must be missing or empty and
receives a flat set of files (a GitHub release has no folders):

    <name>.onnx            the model
    <name>.LICENSE.txt     the licence text of the model's weights
    <name>.NOTICE.txt      who made it, where it comes from, what the licence means for a user
    <name>.<ROLE>          extras (the detector's MODEL_CARD.md and ATTRIBUTION.csv)
    <name>.safetensors     the verified FP32 weights, when ``--source-dir`` has ``weights/<name>/``
    <name>.model.json      the weights' manifest (export/weights/common.py), published with them
    manifest.json          every file with its SHA-256, size and licence
    SHA256SUMS             ``sha256sum -c`` format, every file but itself

Nothing is uploaded: this tool has no network code. The owner decides when a release carries the set
(``docs/design/deployment_profiles_plan.md``, lane 12). ``export/onnx_assets.py`` reads a set back from a
local folder, a ``file://`` URL or the release URL, and the export scripts pin each file by SHA-256.
Standard library plus the converter's manifest model (``export/weights``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / 'export'))

from weights.common import (
    MANIFEST_FILE,
    MODEL_FILE,
    VerificationError,
    read_manifest,
    require_loadable,
)

from src.utils.checksum_list import staging, sums_problems, write_sums
from src.utils.http_download import sha256_file


LICENSE_DIR = Path('scripts/release/onnx_asset_licenses')
CARD_DIR = Path('scripts/release/onnx_asset_cards')
WEIGHTS_DIR = 'weights'  # under --source-dir: one folder per model name, the converter's output
SCHEMA = 1

#: licence id -> (name, text file relative to the repository root)
LICENSES: dict[str, tuple[str, Path]] = {
    'Apache-2.0': ('Apache License 2.0', LICENSE_DIR / 'Apache-2.0.txt'),
    'AGPL-3.0': ('GNU Affero General Public License v3', Path('LICENSE')),
    'InsightFace-weights': (
        'InsightFace model zoo weights: non-commercial research use only',
        LICENSE_DIR / 'InsightFace-weights.txt',
    ),
}


class PublishError(Exception):
    """The set cannot be built (a missing file, an unknown name, a folder that is not empty)."""


@dataclass(frozen=True)
class Extra:
    """A file shipped beside a model: from the source tree (``source``) or the repository (``repo``)."""

    role: str
    source: str | None = None
    repo: Path | None = None


@dataclass(frozen=True)
class Asset:
    name: str
    onnx: str  # relative to the source folder, as the installer's export steps write it
    license_id: str
    origin: str
    notice: str
    extras: tuple[Extra, ...] = ()


_PE = (
    'Meta Perception Encoder (PE-Core-L14-336), https://github.com/facebookresearch/perception_models, '
    'weights facebook/PE-Core-L14-336 on the HuggingFace Hub. Apache License 2.0.'
)
_OCR = (
    'PaddlePaddle PP-OCRv6 medium (official ONNX export, Apache License 2.0), '
    'https://huggingface.co/PaddlePaddle, https://github.com/PaddlePaddle/PaddleOCR.'
)
_FACES = (
    'InsightFace buffalo_l model zoo, https://github.com/deepinsight/insightface. The code is MIT; these '
    'WEIGHTS are for non-commercial research use only (see the licence text).'
)
_YOLO = (
    'Ultralytics YOLO11s, NMS-free end-to-end export, https://github.com/ultralytics/ultralytics. '
    'AGPL-3.0: the source of OpenProcessor, which builds and serves this model, is the corresponding source.'
)
_YOLO26 = (
    'Ultralytics YOLO26 small (yolo26s.pt), NMS-free end-to-end export for the video engine (export/video_models.py), '
    'https://github.com/ultralytics/ultralytics. AGPL-3.0: the source of OpenProcessor, which builds and '
    'serves this model, is the corresponding source. The labels.txt beside it is the COCO class list.'
)
_DETECTOR = (
    'OpenProcessor licence plate detector (YOLO26n, one class), trained by this project on Open Images V7 '
    'images listed as CC BY 2.0 with CC BY 4.0 annotations (Google LLC); the author and original URL of every '
    'training image are in the ATTRIBUTION.csv beside it. Base weights yolo26n.pt (Ultralytics, AGPL-3.0). '
    'Intended use: reading plates in your own photos; not for surveillance and not for finding the owner of a '
    'vehicle. AGPL-3.0. Read the MODEL_CARD.md beside it.'
)


def _named_by_file(onnx: str, license_id: str, origin: str, notice: str) -> Asset:
    """An asset named by its ONNX file, which is the model's name in the export step."""
    return Asset(Path(onnx).stem, onnx, license_id, origin, notice)


ASSETS: tuple[Asset, ...] = (
    _named_by_file('pytorch_models/pe_image_encoder.onnx', 'Apache-2.0', 'PE-Core', _PE),
    _named_by_file('pytorch_models/pe_crop_encoder.onnx', 'Apache-2.0', 'PE-Core', _PE),
    _named_by_file('pytorch_models/pe_text_encoder.onnx', 'Apache-2.0', 'PE-Core', _PE),
    Asset(
        'yolov11_small_end2end',
        'models/yolov11_small_end2end/1/model.onnx',
        'AGPL-3.0',
        'Ultralytics YOLO11',
        _YOLO,
    ),
    Asset(
        'yolo26_small_end2end',
        'pytorch_models/video/yolo26_small/model.fp32.onnx',
        'AGPL-3.0',
        'Ultralytics YOLO26',
        _YOLO26,
        (Extra('labels.txt', source='pytorch_models/video/yolo26_small/labels.txt'),),
    ),
    Asset(
        'ppocrv6_det_medium',
        'pytorch_models/paddleocr/ppocrv6_det_medium.onnx',
        'Apache-2.0',
        'PP-OCRv6',
        _OCR,
    ),
    Asset(
        'ppocrv6_rec_medium',
        'pytorch_models/paddleocr/ppocrv6_rec_medium.onnx',
        'Apache-2.0',
        'PP-OCRv6',
        _OCR,
    ),
    _named_by_file(
        'pytorch_models/scrfd_10g_bnkps.onnx',
        'InsightFace-weights',
        'InsightFace SCRFD',
        _FACES,
    ),
    _named_by_file(
        'pytorch_models/arcface_w600k_r50.onnx',
        'InsightFace-weights',
        'InsightFace ArcFace',
        _FACES,
    ),
    Asset(
        'identity_text_detector',
        'pytorch_models/identity_text_detector/identity_text_detector.onnx',
        'AGPL-3.0',
        'OpenProcessor',
        _DETECTOR,
        (
            Extra('MODEL_CARD.md', repo=CARD_DIR / 'identity_text_detector.md'),
            Extra(
                'ATTRIBUTION.csv', source='pytorch_models/identity_text_detector/ATTRIBUTION.csv'
            ),
        ),
    ),
)


def _inputs(asset: Asset, source: Path) -> dict[str, Path]:
    """``output file name -> file to copy`` for one asset; PublishError names every missing file."""
    files = {
        f'{asset.name}.onnx': source / asset.onnx,
        f'{asset.name}.LICENSE.txt': ROOT / LICENSES[asset.license_id][1],
    }
    for extra in asset.extras:
        path = source / extra.source if extra.source else ROOT / str(extra.repo)
        files[f'{asset.name}.{extra.role}'] = path
    missing = sorted(str(p) for p in files.values() if not p.is_file())
    if missing:
        raise PublishError(f'{asset.name}: missing file(s): {", ".join(missing)}')
    return files


def _weights(asset: Asset, source: Path) -> dict[str, Path]:
    """The converted weights of one asset, ``output name -> file``; empty when it has none yet.

    Raises:
        PublishError: the folder exists but its manifest did not pass verification or no longer matches.
    """
    folder = source / WEIGHTS_DIR / asset.name
    if not folder.is_dir():
        return {}
    try:
        manifest = require_loadable(folder)
    except VerificationError as exc:
        raise PublishError(f'{asset.name}: weights are not publishable: {exc}') from exc
    if manifest.name != asset.name:
        raise PublishError(f'{asset.name}: weights folder holds the model {manifest.name!r}')
    return {
        f'{asset.name}.safetensors': folder / MODEL_FILE,
        f'{asset.name}.model.json': folder / MANIFEST_FILE,
    }


def _notice(asset: Asset) -> str:
    name, _ = LICENSES[asset.license_id]
    return f'{asset.name}\nOrigin: {asset.origin}\nLicence: {asset.license_id} ({name})\n\n{asset.notice}\n'


def _select(only: list[str] | None) -> tuple[Asset, ...]:
    if only is None:
        return ASSETS
    known = {a.name for a in ASSETS}
    unknown = sorted(set(only) - known)
    if unknown:
        raise PublishError(
            f'unknown model name(s): {", ".join(unknown)} (known: {", ".join(sorted(known))})'
        )
    return tuple(a for a in ASSETS if a.name in only)


def publish(source: Path, out: Path, *, release: str, only: list[str] | None = None) -> Path:
    """Write the asset set of ``only`` (default every model) into ``out``; returns ``out``.

    Raises:
        PublishError: ``out`` is not empty, a name is unknown or a source file is missing. Nothing is
            written when a source file is missing; a failure while copying removes what was written.
    """
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise PublishError(f'{out} is not empty')
    chosen = _select(only)
    plan = [(asset, _inputs(asset, source), _weights(asset, source)) for asset in chosen]
    with staging(out):
        models = [_write_asset(asset, files, weights, out) for asset, files, weights in plan]
        (out / 'manifest.json').write_text(
            json.dumps({'schema': SCHEMA, 'release': release, 'models': models}, indent=2) + '\n',
            encoding='utf-8',
        )
        write_sums(out)
    return out


def _write_asset(
    asset: Asset, files: dict[str, Path], weights: dict[str, Path], out: Path
) -> dict[str, object]:
    for name, path in {**files, **weights}.items():
        shutil.copyfile(path, out / name)
    notice = out / f'{asset.name}.NOTICE.txt'
    notice.write_text(_notice(asset), encoding='utf-8')
    onnx = out / f'{asset.name}.onnx'
    licence_name, _ = LICENSES[asset.license_id]
    entry: dict[str, object] = {
        'name': asset.name,
        'file': onnx.name,
        'sha256': sha256_file(onnx),
        'bytes': onnx.stat().st_size,
        'origin': asset.origin,
        'license': {
            'id': asset.license_id,
            'name': licence_name,
            'text_file': f'{asset.name}.LICENSE.txt',
            'notice_file': notice.name,
        },
        'extras': {
            e.role: {
                'file': f'{asset.name}.{e.role}',
                'sha256': sha256_file(out / f'{asset.name}.{e.role}'),
            }
            for e in asset.extras
        },
    }
    if weights:
        entry['weights'] = {
            'file': f'{asset.name}.safetensors',
            'sha256': sha256_file(out / f'{asset.name}.safetensors'),
            'manifest_file': f'{asset.name}.model.json',
            'manifest_sha256': sha256_file(out / f'{asset.name}.model.json'),
        }
    return entry


def verify(folder: Path, only: list[str] | None = None) -> list[str]:
    """What is wrong with a published set: a file that differs from SHA256SUMS or the manifest, a missing
    or an unlisted file, and a model the set does not carry (``only`` names the models it must carry,
    default every model of the table). An empty list is a good set."""
    sums_file = folder / 'SHA256SUMS'
    manifest_file = folder / 'manifest.json'
    if not sums_file.is_file() or not manifest_file.is_file():
        return [f'{folder}: no SHA256SUMS or manifest.json']
    _, problems = sums_problems(folder)
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    problems += [
        f'{m["file"]}: manifest SHA-256 differs from the file'
        for m in manifest['models']
        if (folder / m['file']).is_file() and sha256_file(folder / m['file']) != m['sha256']
    ]
    problems += _weights_problems(folder, manifest['models'])
    carried = {m['name'] for m in manifest['models']}
    problems += [
        f'{a.name}: not in the set (the manifest lists {sorted(carried)})'
        for a in _select(only)
        if a.name not in carried
    ]
    return problems


def _weights_problems(folder: Path, models: list[dict[str, object]]) -> list[str]:
    """A published weights pair must match the manifest and the verified model.json it carries."""
    problems: list[str] = []
    for model in models:
        weights = model.get('weights')
        if not isinstance(weights, dict):
            continue
        for key, sha_key in (('file', 'sha256'), ('manifest_file', 'manifest_sha256')):
            path = folder / weights[key]
            if not path.is_file() or sha256_file(path) != weights[sha_key]:
                problems.append(f'{weights[key]}: manifest SHA-256 differs from the file')
        manifest_path = folder / weights['manifest_file']
        weights_path = folder / weights['file']
        if manifest_path.is_file() and weights_path.is_file():
            try:
                parsed = read_manifest(manifest_path)
            except VerificationError:
                problems.append(f'{weights["manifest_file"]}: not a valid model.json')
                continue
            if not parsed.verification.passed:
                problems.append(f'{weights["manifest_file"]}: verification did not pass')
            elif parsed.file.sha256 != sha256_file(weights_path):
                problems.append(f'{weights["file"]}: differs from the SHA-256 in its model.json')
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=2)[0])
    parser.add_argument('--source-dir', type=Path, help='folder with the install layout')
    parser.add_argument('--out', type=Path, help='new or empty folder for the asset set')
    parser.add_argument('--release', help='release version (default: the VERSION file)')
    parser.add_argument(
        '--only',
        nargs='+',
        metavar='NAME',
        help='publish only these models (with --verify: the models the set must carry)',
    )
    parser.add_argument('--verify', type=Path, metavar='DIR', help='check a built set and exit')
    args = parser.parse_args(argv)
    try:
        if args.verify:
            problems = verify(args.verify, args.only)
            for problem in problems:
                print(f'ERROR: {problem}', file=sys.stderr)
            return 1 if problems else 0
        if not (args.source_dir and args.out):
            parser.error('--source-dir and --out are required')
        release = args.release or (ROOT / 'VERSION').read_text(encoding='utf-8').strip()
        out = publish(args.source_dir, args.out, release=release, only=args.only)
    except PublishError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(f'wrote {out} ({len(list(out.iterdir()))} files); nothing was uploaded')
    return 0


if __name__ == '__main__':
    sys.exit(main())
