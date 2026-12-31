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

import fused_onnx
import model_store
from scrfd_constants import DOWNLOAD_PINS, ONNX_FILENAME
from scrfd_end2end import FACE_CLASS_NAMES, build_end2end
from scrfd_onnx import download_onnx, make_batch_dynamic
from video_quantize import CALIBRATION_COUNT, calibration_photos, photos_with_class, quantize_int8

from src.domain.model_families import ONE2ONE
from src.utils.http_download import sha256_file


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
    #: The pixel the photo engine's letterbox pads this model's input with; the calibration of
    #: the INT8 graph uses it. Not part of the manifest.
    pad_fill: int


#: YOLO26 takes RGB ``v / 255`` (``add_uint8_input`` without mean and std, the photo engine's
#: preprocessing) and its letterbox is centred (``engine/crates/frame_engine/src/geometry.rs``).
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
        pad_fill=114,
    ),
    'scrfd_10g': VideoModel(
        name='scrfd_10g',
        role='faces',
        input=SCRFD_INPUT,
        licence=(
            'MIT (InsightFace code); the pretrained scrfd_10g_bnkps weights: non-commercial '
            'research use only, as ATTRIBUTION.md records'
        ),
        pad_fill=0,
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

    The graph is ``fused_onnx.export_fused_onnx``'s, which refuses any output but
    ``[batch, 300, 6]``, written under ``<out>/.export``. ``model`` is the loaded Ultralytics model
    (loaded from the pinned weights file when ``None``).

    Raises:
        RuntimeError: The weights are not a usable file, the export has no class names, or the
            graph is not the one-to-one head's ``[batch, 300, 6]``.
    """
    pt_file = Path(fused_onnx.YOLO26_SMALL_PT)
    problem = fused_onnx.validate_pt_file(str(pt_file))
    if problem is not None:
        raise RuntimeError(problem)
    staging = out / '.export'
    try:
        staging.mkdir(parents=True, exist_ok=True)
        # Ultralytics writes the ONNX beside the weights it loaded, and their folder may be read-only
        copy = shutil.copy2(pt_file, staging / pt_file.name)
        yolo = model if model is not None else fused_onnx.load_model(str(copy))
        class_names = fused_onnx.extract_class_names(yolo)
        if not class_names:
            raise RuntimeError('the YOLO26 export has no class names (model.names is empty)')
        staged, kind, _ = fused_onnx.export_fused_onnx(
            yolo, fused_onnx.YOLO26_SMALL_NAME, EXPORT_BATCH, staging
        )
        if kind != ONE2ONE:
            raise RuntimeError(f'{YOLO_SOURCE_PT} has the {kind} head, not the one-to-one head')
        folder = out / 'yolo26_small'
        folder.mkdir(parents=True, exist_ok=True)
        onnx_path = folder / 'model.fp32.onnx'
        shutil.move(staged, onnx_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    labels = fused_onnx.save_labels_file(class_names, folder)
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
    ``make_batch_dynamic`` and ``scrfd_end2end`` appends the decode, the score
    threshold, NMS and the padding to ``[batch, 300, 6]`` (class 0 = ``face``).

    Raises:
        RuntimeError: The download failed or the graph is not ``[batch, 300, 6]``.
    """
    staging = out / '.export'
    folder = out / 'scrfd_10g'
    try:
        staging.mkdir(parents=True, exist_ok=True)
        raw = model_store.SOURCE_DIR / ONNX_FILENAME
        if not download_onnx(raw):
            raise RuntimeError('the pinned SCRFD download failed')
        batched = make_batch_dynamic(raw, staging / 'scrfd_batched.onnx')
        folder.mkdir(parents=True, exist_ok=True)
        onnx_path = build_end2end(batched, folder / 'model.fp32.onnx')
        fused_onnx.inspect_fused_output(onnx_path)
        source_sha = sha256_file(raw)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    labels = fused_onnx.save_labels_file(FACE_CLASS_NAMES, folder)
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


def parse_precisions(text: str) -> list[str]:
    """The manifest's precisions for ``--precision``'s words: ``fp16`` is the FP32 graph ``nvinfer``
    builds as FP16 (always exported, INT8 is quantised from it), ``int8`` the Q/DQ graph.

    Raises:
        ValueError: A word is neither ``fp16`` nor ``int8``.
    """
    words = [w.strip() for w in text.split(',') if w.strip()]
    unknown = [w for w in words if w not in ('fp16', 'int8')]
    if unknown or not words:
        raise ValueError(f'--precision takes fp16 and int8, got {text!r}')
    return ['fp32'] + (['int8_qdq'] if 'int8' in words else [])


def read_photo_list(list_file: Path, root: Path | None) -> list[Path]:
    """The photos a list file names, one path per line (relative ones under ``root``)."""
    lines = [line.strip() for line in list_file.read_text().splitlines() if line.strip()]
    return [root / line if root is not None else Path(line) for line in lines]


def people_photos(out: Path, photos: list[Path]) -> list[Path]:
    """The first ``CALIBRATION_COUNT`` photos in which the FP32 YOLO26 graph finds a person.

    The class id is read from the YOLO26 labels file by name, never assumed.
    """
    import onnxruntime as ort

    graph = out / 'yolo26_small' / 'model.fp32.onnx'
    labels = (out / 'yolo26_small' / 'labels.txt').read_text().splitlines()
    session = ort.InferenceSession(str(graph), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    spec = MODELS['yolo26_small']
    return photos_with_class(
        lambda batch: session.run(None, {input_name: batch})[0],
        photos,
        spec.input,
        spec.pad_fill,
        labels.index('person'),
        CALIBRATION_COUNT,
    )


def write_calibration_list(out: Path, name: str, photos: list[Path]) -> str:
    """``calibration_<name>.txt`` beside the manifest: the photos the INT8 graph was calibrated on."""
    target = out / f'calibration_{name}.txt'
    target.write_text(''.join(f'{photo}\n' for photo in photos))
    return target.name


def export_int8(
    out: Path, name: str, candidates: list[Path], *, quantize: Any = None
) -> dict[str, Any]:
    """The INT8 Q/DQ entry of ``name``: its FP32 graph quantised on ``CALIBRATION_COUNT`` photos.

    SCRFD calibrates on the photos that show a person first. The list of photos used is written
    beside the manifest.
    """
    model = MODELS[name]
    folder = out / name
    fp32 = folder / 'model.fp32.onnx'
    people = people_photos(out, candidates) if name == 'scrfd_10g' else []
    photos = calibration_photos(candidates, people)
    listing = write_calibration_list(out, name, photos)
    target = quantize_int8(
        fp32,
        folder / 'model.int8_qdq.onnx',
        name=name,
        spec=model.input,
        fill=model.pad_fill,
        photos=photos,
        quantize=quantize,
    )
    return make_entry(
        model,
        'int8_qdq',
        onnx=target.relative_to(out).as_posix(),
        labels=(folder / 'labels.txt').relative_to(out).as_posix(),
        sha256=sha256_file(target),
        source=(
            f'ModelOpt {metadata.version("nvidia-modelopt")} int8 PTQ of {fp32.name} sha256 '
            f'{sha256_file(fp32)}, calibrated on {len(photos)} photos ({listing}), '
            'decode, NMS and detection head kept FP32'
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Export the video engine detectors and manifest')
    parser.add_argument(
        '--models',
        type=lambda text: text.split(','),
        default=list(MODELS),
        help=f'comma-separated: {", ".join(MODELS)} (default: all)',
    )
    parser.add_argument(
        '--precision',
        type=parse_precisions,
        default=parse_precisions('fp16'),
        help='comma-separated: fp16 (the FP32 graph nvinfer builds as FP16, always written) and '
        'int8 (adds the Q/DQ graph; needs --calibration-list)',
    )
    parser.add_argument(
        '--calibration-list',
        type=Path,
        help='file of public photo paths, one per line (op-bench-v1 coco2k.txt)',
    )
    parser.add_argument(
        '--calibration-root', type=Path, help="folder the list file's relative paths are under"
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
    if 'int8_qdq' in args.precision and args.calibration_list is None:
        logger.error('--precision int8 needs --calibration-list')
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    try:
        if 'scrfd_10g' in args.models:
            entries += export_scrfd(args.out)
        if 'yolo26_small' in args.models:
            entries += export_yolo26(args.out)
        if 'int8_qdq' in args.precision:
            candidates = read_photo_list(args.calibration_list, args.calibration_root)
            # YOLO26 first: SCRFD's calibration reads its FP32 graph to find the people
            entries += [
                export_int8(args.out, n, candidates)
                for n in ('yolo26_small', 'scrfd_10g')
                if n in args.models
            ]
        write_manifest(args.out, entries)
    except (RuntimeError, ValueError, OSError):
        logger.exception('Video model export failed')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
