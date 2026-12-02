#!/usr/bin/env python3
"""The video engine's detectors as ONNX graphs, and the manifest its entrypoint reads.

The engine builds its TensorRT engines from these files with ``nvinfer`` inside its own
container, so nothing here builds an engine. Every graph ends in the same tensor
``[batch, 300, 6]`` (``x1, y1, x2, y2, score, class`` in letterboxed input pixels): YOLO26's
one-to-one head already does, and the SCRFD graph gets its decode and NMS appended
(``scrfd_end2end.py``), so one small parser serves both.

Layout of the output folder (default ``/app/pytorch_models/video``, ``pytorch_models/video/`` on
the host)::

    manifest.json                      schema ``op-video-models-1``
    <model>/model.fp32.onnx            the graph ``nvinfer`` builds FP16 from (``network-mode=2``)
    <model>/model.int8_qdq.onnx        the explicitly quantised graph (``video_quantize.py``)
    <model>/labels.txt                 class names, one per line, in index order

Usage (in the ``model-export`` image)::

    docker compose run --rm --no-deps -T model-export python /app/export/video_models.py \\
        --models yolo26_small --precision fp16
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import ultralytics_export
from hub_pins import sha256_file
from scrfd_constants import DOWNLOAD_PINS, ONNX_FILENAME
from scrfd_end2end import FACE_CLASS_NAMES, build_end2end
from scrfd_onnx import download_onnx, make_batch_dynamic
from yolo_model_config import extract_class_names, save_labels_file

from src.domain.model_families import ONE2ONE


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

SCHEMA = 'op-video-models-1'
OUT_DIR = Path('/app/pytorch_models/video')
MANIFEST_NAME = 'manifest.json'
OUTPUT_KIND = 'end2end_300x6'
ROLES = ('objects', 'faces', 'reid')
#: ``fp32`` is the graph ``nvinfer`` builds as FP16 (``network-mode=2``); ``int8_qdq`` is the
#: explicitly quantised graph. The command line says ``fp16`` and ``int8``, the engine's words.
PRECISIONS = ('fp32', 'int8_qdq')
ENTRY_FIELDS = (
    'name',
    'role',
    'onnx',
    'precision',
    'input',
    'labels',
    'output',
    'sha256',
    'licence',
    'source',
)
#: The ``nvinfer`` configuration keys that describe a model's input, one per manifest ``input`` key
#: (https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvinfer.html,
#: "Gst-nvinfer File Configuration Specifications"). ``offsets`` are the means subtracted before
#: ``net-scale-factor`` multiplies: ``y = net-scale-factor * (x - offsets)``; ``model-color-format``
#: is 0 for RGB, 1 for BGR, 2 for GRAY.
INPUT_KEYS = (
    'infer-dims',
    'model-color-format',
    'net-scale-factor',
    'offsets',
    'maintain-aspect-ratio',
    'symmetric-padding',
)
#: The batch the Ultralytics export is traced at; the batch axis stays dynamic (``dynamic=True``).
EXPORT_BATCH = 16
YOLO_SOURCE_PT = 'yolo26s.pt'
_SHA256 = re.compile(r'[0-9a-f]{64}')


@dataclass(frozen=True)
class VideoModel:
    """What the manifest says about one detector, whatever its precision."""

    name: str
    role: str
    input: dict[str, Any]
    licence: str


#: YOLO26 takes RGB ``v / 255`` (``add_uint8_input`` without mean and std, the photo engine's
#: preprocessing) and its letterbox is centred (``native/frame_engine/src/geometry.rs``).
YOLO_INPUT: dict[str, Any] = {
    'infer-dims': [3, 640, 640],
    'model-color-format': 0,
    'net-scale-factor': 1 / 255,
    'offsets': [0.0, 0.0, 0.0],
    'maintain-aspect-ratio': 1,
    'symmetric-padding': 1,
}

#: SCRFD takes RGB ``(v - 127.5) / 128`` (``UINT8_MEAN`` and ``UINT8_STD``) and the photo engine puts
#: the frame at the top-left of the input (``passes.rs`` ``whole_pass``), which is the ``nvinfer``
#: default (``symmetric-padding=0``).
SCRFD_INPUT: dict[str, Any] = {
    'infer-dims': [3, 640, 640],
    'model-color-format': 0,
    'net-scale-factor': 1 / 128,
    'offsets': [127.5, 127.5, 127.5],
    'maintain-aspect-ratio': 1,
    'symmetric-padding': 0,
}

MODELS: dict[str, VideoModel] = {
    'yolo26_small': VideoModel(
        name='yolo26_small',
        role='objects',
        input=YOLO_INPUT,
        licence='AGPL-3.0 (Ultralytics YOLO26 weights and export code)',
    ),
    'scrfd_10g': VideoModel(
        name='scrfd_10g',
        role='faces',
        input=SCRFD_INPUT,
        licence=(
            'MIT (InsightFace code); the pretrained scrfd_10g_bnkps weights: non-commercial '
            'research use only, as ATTRIBUTION.md records'
        ),
    ),
}


def make_entry(
    model: VideoModel, precision: str, *, onnx: str, labels: str, sha256: str, source: str
) -> dict[str, Any]:
    """One manifest entry: the fields of ``INTERFACE.md`` (``op-video-models-1``), in order."""
    return {
        'name': model.name,
        'role': model.role,
        'onnx': onnx,
        'precision': precision,
        'input': dict(model.input),
        'labels': labels,
        'output': OUTPUT_KIND,
        'sha256': sha256,
        'licence': model.licence,
        'source': source,
    }


def check_entry(entry: dict[str, Any], root: Path) -> None:
    """Refuse an entry the engine could not trust.

    Raises:
        ValueError: A field is missing or empty, or a name is not one this schema knows, or the
            ONNX file or the labels file is not under ``root``.
    """
    name = entry.get('name', '?')
    for field in ENTRY_FIELDS:
        if field not in entry:
            raise ValueError(f'{name}: manifest entry has no {field}')
    for field in ('licence', 'labels', 'onnx', 'source'):
        if not isinstance(entry[field], str) or not entry[field].strip():
            raise ValueError(f'{name}: manifest entry has an empty {field}')
    if not isinstance(entry['sha256'], str) or not _SHA256.fullmatch(entry['sha256']):
        raise ValueError(f'{name}: manifest entry sha256 is not a SHA-256 hex digest')
    for field, allowed in (('role', ROLES), ('precision', PRECISIONS), ('output', (OUTPUT_KIND,))):
        if entry[field] not in allowed:
            raise ValueError(
                f'{name}: manifest entry {field} {entry[field]!r} is not one of {allowed}'
            )
    if set(entry['input']) != set(INPUT_KEYS):
        raise ValueError(f'{name}: manifest entry input keys are not {INPUT_KEYS}')
    for field in ('onnx', 'labels'):
        path = root / entry[field]
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(
                f'{name}: manifest entry {field} {entry[field]!r} is not a file under {root}'
            )


def write_manifest(root: Path, entries: list[dict[str, Any]]) -> Path:
    """Write ``manifest.json`` under ``root`` once every entry is checked; nothing on a refusal."""
    for entry in entries:
        check_entry(entry, root)
    target = root / MANIFEST_NAME
    scratch = target.with_suffix('.json.tmp')
    scratch.write_text(json.dumps({'schema': SCHEMA, 'models': entries}, indent=2) + '\n')
    scratch.replace(target)
    logger.info(f'Manifest written: {target} ({len(entries)} entries)')
    return target


def _yolo_source(pt_file: Path) -> str:
    """Where the YOLO26 graph came from: the weights file by hash and the exporting package."""
    return (
        f'{YOLO_SOURCE_PT} sha256 {sha256_file(pt_file)}; ultralytics '
        f'{metadata.version("ultralytics")} export, one-to-one head, nms=False'
    )


def export_yolo26(out: Path, *, model: Any = None) -> list[dict[str, Any]]:
    """Export YOLO26 small as ``<out>/yolo26_small/model.fp32.onnx`` with its labels.

    The graph is the photo stack's own export (``ultralytics_export.export_fused_onnx``, which
    refuses any output but ``[batch, 300, 6]``), written under ``<out>/.export`` so the photo
    stack's ``yolo26_small_end2end`` is never touched. ``model`` is the loaded Ultralytics model
    (loaded from the pinned weights file when ``None``).

    Raises:
        RuntimeError: The weights are not a usable file, the export has no class names, or the
            graph is not the one-to-one head's ``[batch, 300, 6]``.
    """
    config = ultralytics_export.DEFAULT_MODELS['yolo26_small']
    pt_file = Path(config['pt_file'])
    problem = ultralytics_export.validate_pt_file(str(pt_file))
    if problem is not None:
        raise RuntimeError(problem)
    yolo = model if model is not None else ultralytics_export.load_model(str(pt_file))
    class_names = extract_class_names(yolo)
    if not class_names:
        raise RuntimeError('the YOLO26 export has no class names (model.names is empty)')
    staging = out / '.export'
    try:
        staged, kind, _ = ultralytics_export.export_fused_onnx(
            yolo, config['triton_name'], EXPORT_BATCH, out_dir=staging
        )
        if kind != ONE2ONE:
            raise RuntimeError(f'{YOLO_SOURCE_PT} has the {kind} head, not the one-to-one head')
        folder = out / 'yolo26_small'
        folder.mkdir(parents=True, exist_ok=True)
        onnx_path = folder / 'model.fp32.onnx'
        shutil.move(staged, onnx_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    labels = save_labels_file(class_names, folder)
    assert labels is not None  # class_names is not empty  # nosec B101
    return [
        make_entry(
            MODELS['yolo26_small'],
            'fp32',
            onnx=onnx_path.relative_to(out).as_posix(),
            labels=labels.relative_to(out).as_posix(),
            sha256=sha256_file(onnx_path),
            source=_yolo_source(pt_file),
        )
    ]


def export_scrfd(out: Path) -> list[dict[str, Any]]:
    """Export SCRFD 10G as ``<out>/scrfd_10g/model.fp32.onnx`` with its decode and NMS in the graph.

    The pinned download (``scrfd_onnx.download_onnx``, SHA-256 checked) is batch-patched by the
    photo stack's own ``make_batch_dynamic`` and ``scrfd_end2end`` appends the decode, the score
    threshold, NMS and the padding to ``[batch, 300, 6]`` (class 0 = ``face``).

    Raises:
        RuntimeError: The download failed or the graph is not ``[batch, 300, 6]``.
    """
    staging = out / '.export'
    folder = out / 'scrfd_10g'
    try:
        raw = staging / ONNX_FILENAME
        if not download_onnx(raw):
            raise RuntimeError('the pinned SCRFD download failed')
        batched = make_batch_dynamic(raw, staging / 'scrfd_batched.onnx')
        folder.mkdir(parents=True, exist_ok=True)
        onnx_path = build_end2end(batched, folder / 'model.fp32.onnx')
        ultralytics_export.inspect_fused_output(onnx_path)
        source_sha = sha256_file(raw)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    labels = save_labels_file(FACE_CLASS_NAMES, folder)
    assert labels is not None  # one class name  # nosec B101
    pin = DOWNLOAD_PINS[0]
    return [
        make_entry(
            MODELS['scrfd_10g'],
            'fp32',
            onnx=onnx_path.relative_to(out).as_posix(),
            labels=labels.relative_to(out).as_posix(),
            sha256=sha256_file(onnx_path),
            source=(
                f'scrfd_10g_bnkps.onnx sha256 {source_sha} ({pin.repo_id}@{pin.revision}), '
                'batch-patched by scrfd_onnx.make_batch_dynamic, decode and NMS appended by '
                'scrfd_end2end'
            ),
        )
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Export the video engine detectors and manifest')
    parser.add_argument(
        '--models',
        type=lambda text: text.split(','),
        default=list(MODELS),
        help=f'comma-separated: {", ".join(MODELS)} (default: all)',
    )
    parser.add_argument(
        '--out', type=Path, default=OUT_DIR, help=f'output folder (default: {OUT_DIR})'
    )
    parser.add_argument('--verbose', '-v', action='store_true', help='DEBUG logging')
    return parser


def main() -> int:
    """Export the chosen models and write the manifest; the exit code is 1 when one fails."""
    args = build_parser().parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    unknown = [name for name in args.models if name not in MODELS]
    if unknown:
        logger.error(f'Unknown models {unknown}; available: {", ".join(MODELS)}')
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    try:
        if 'scrfd_10g' in args.models:
            entries += export_scrfd(args.out)
        if 'yolo26_small' in args.models:
            entries += export_yolo26(args.out)
        write_manifest(args.out, entries)
    except (RuntimeError, ValueError, OSError):
        logger.exception('Video model export failed')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
