#!/usr/bin/env python3
"""
Plate detector (``identity_text_detector``): fetch the released ONNX, check it and build the engine.

The detector is OpenProcessor's own YOLO26n trained on Open Images plates (``docs/research/
identity_text_detector_eval.md``). Its ONNX is a release asset (``scripts/release/
publish_onnx_assets.py``), not something an install can export: the weights come from a training run.
This script fetches ``identity_text_detector.onnx`` from the asset source (``export/onnx_assets.py``: a
folder, a ``file://`` URL or the release URL, ``OP_ONNX_ASSET_SOURCE``), refuses a file that is not the
pinned SHA-256, refuses an ONNX without the NMS-free ``[300, 6]`` head (``nms_free_head_problem``, the check
a promote runs) or whose class is not the one in ``labels.txt``, and builds the FP16 engine with
``yolo_trt_build.py`` (TensorRT builds are not portable between GPUs or versions, so it is built on the GPU
that serves it). No INT8: the project's INT8 is opt-in and needs its own calibration.

Usage (in the ``model-export`` image):
    python export/export_identity_text_detector.py                  # fetch, check, build
    python export/export_identity_text_detector.py --skip-tensorrt  # fetch and check only
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

from onnx_assets import AssetError, AssetUnavailableError, fetch

from src.services.training.onnx_head import nms_free_head_problem
from src.services.training.yolo_triton_config import DEFAULT_MAX_BATCH


MODEL_NAME = 'identity_text_detector'
ONNX_FILE = f'{MODEL_NAME}.onnx'
# The published file (``scripts/release/publish_onnx_assets.py`` copies ``best.onnx`` of the run).
ONNX_SHA256 = 'd0f7eec23f21ce3e1c057358c169e2ac9deaaddccc9b1c28d8da02f24b872073'
# The trainer exports the released ONNX for this batch; the engine profile and Triton follow it.
MAX_BATCH = DEFAULT_MAX_BATCH
#: The exit code of "no asset set to install from": the installer reports the group unavailable and goes on
#: (``scripts/lib/model_setup.sh`` reads the marker below in the step log).
EXIT_UNAVAILABLE = 3
UNAVAILABLE_MARKER = 'ONNX assets unavailable'

_PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = _PROJECT_DIR / 'models'
WORK_DIR = (
    Path(f'/app/pytorch_models/{MODEL_NAME}')
    if Path('/app').exists()
    else _PROJECT_DIR / f'pytorch_models/{MODEL_NAME}'
)
PLAN_OUTPUT = MODELS_DIR / MODEL_NAME / '1/model.plan'


def check_onnx(onnx_path: Path, labels_path: Path) -> None:
    """Raise ``ValueError`` unless the graph has the NMS-free head and the one class of ``labels.txt``."""
    import onnx

    problem = nms_free_head_problem(onnx_path)
    if problem is not None:
        raise ValueError(f'{onnx_path}: {problem}')
    meta = {
        p.key: p.value for p in onnx.load(str(onnx_path), load_external_data=False).metadata_props
    }
    names = ast.literal_eval(meta.get('names', '{}'))
    labels = [
        line.strip()
        for line in labels_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if sorted(names) != list(range(len(labels))) or [names[i] for i in sorted(names)] != labels:
        raise ValueError(
            f'{onnx_path}: classes {names} are not the classes of {labels_path}: {labels}'
        )


def build(onnx_path: Path) -> Path:
    """The FP16 plan at ``PLAN_OUTPUT``, with the shipped ``config.pbtxt`` kept or written beside it.

    Raises:
        RuntimeError: the TensorRT build failed.
    """
    from trt_build_settings import max_batch as engine_max_batch
    from yolo_triton_config import check_served_batch, save_fused_config
    from yolo_trt_build import build_fused_engine

    from src.domain.fused_detector_config import FUSED_OUTPUT_DIMS, FUSED_OUTPUT_NAME

    batch = engine_max_batch('yolo', MAX_BATCH)
    model_dir = PLAN_OUTPUT.parent.parent
    check_served_batch(onnx_path, model_dir, batch, overwrite=False)
    if not build_fused_engine(onnx_path, PLAN_OUTPUT, batch):
        raise RuntimeError('TensorRT engine build failed (see the log above)')
    save_fused_config(
        model_dir, MODEL_NAME, batch, FUSED_OUTPUT_NAME, list(FUSED_OUTPUT_DIMS), overwrite=False
    )
    return PLAN_OUTPUT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=2)[1])
    parser.add_argument('--skip-tensorrt', action='store_true', help='stop after the checks')
    parser.add_argument(
        '--asset-source',
        help='folder, file:// URL or https:// base URL of the asset set (default: OP_ONNX_ASSET_SOURCE, '
        'else the release URL of this version)',
    )
    args = parser.parse_args(argv)
    try:
        onnx_path = fetch(ONNX_FILE, WORK_DIR / ONNX_FILE, ONNX_SHA256, source=args.asset_source)
        check_onnx(onnx_path, MODELS_DIR / MODEL_NAME / 'labels.txt')
        print(f'onnx: {onnx_path}')
        if args.skip_tensorrt:
            return 0
        print(f'plan: {build(onnx_path)}')
    except AssetUnavailableError as exc:
        print(
            f'{UNAVAILABLE_MARKER}: {exc}. Set OP_ONNX_ASSET_SOURCE (in .env) to a folder, a file:// URL or an '
            'https:// URL of the asset set (scripts/release/publish_onnx_assets.py builds one), then run '
            './openprocessor models install --only identity_text_detector. The group is skipped; '
            'the install goes on without plate detection.',
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE
    except (AssetError, ValueError, RuntimeError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
