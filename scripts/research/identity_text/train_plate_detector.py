"""Train the registered plate-detector recipe (run R-DET) with the product's own trainer.

Runs inside the trainer image (``docker/trainer``): it builds a run spec, validates it with the trainer's
``parse_and_validate_spec`` and calls ``trainer.run_training``, so the arguments handed to Ultralytics
(``build_train_kwargs``), the CUDA out-of-memory back-off, the ONNX export and the test-split evaluation are the
product's. The recipe is registered in ``docs/research/identity_text_detector_eval.md`` and is the repo's ``nano``
profile with 100 epochs; a test ties ``RECIPE`` to the profile table.

    docker run --rm --gpus device=0 --shm-size 8g --entrypoint python -w /app -e PYTHONPATH=/app \\
        -v <set>:/data/set -v <out>:/out -v <this file>:/work/train_plate_detector.py:ro \\
        <trainer image> /work/train_plate_detector.py --dataset /data/set --out /out --gpu 0

``--gpu`` is the HOST card id (never 1) and must be the card ``--gpus device=`` attaches. The training data is the
public set written by ``scripts/datasets/fetch_openimages_plate_detector.py``; the run mounts no project and no
private store. Ultralytics arguments: https://docs.ultralytics.com/modes/train/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


MODEL_FAMILY = 'yolo26'
MODEL_SIZE = 'n'
WEIGHTS_SHA256 = (
    '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'  # yolo26n.pt, assets v8.4.0
)
FORBIDDEN_GPU = 1
RUN_NAME = 'identity_text_detector'

# The `nano` profile of src/services/training/profiles.py with epochs 100 and patience 20 (registered).
RECIPE: dict[str, Any] = {
    'epochs': 100,
    'patience': 20,
    'batch': 64,
    'imgsz': 640,
    'optimizer': 'MuSGD',
    'lr0': 0.0054,
    'momentum': 0.947,
    'weight_decay': 0.00064,
    'mosaic': 0.909,
    'mixup': 0.012,
    'copy_paste': 0.075,
    'seed': 20261205,
}


def _hosts(gpu: str) -> list[int]:
    hosts = [int(t) for t in gpu.split(',') if t.strip()]
    if not hosts or FORBIDDEN_GPU in hosts:
        raise ValueError(f'GPU {gpu!r} refused: name host cards 0 or 2 (GPU 1 is never used)')
    return hosts


def build_job_spec(export_dir: Path, weights: Path, gpu: str, run_name: str) -> dict[str, Any]:
    """A run spec with no project: the trainer reads this one folder and nothing else."""
    _hosts(gpu)
    return {
        'model_family': MODEL_FAMILY,
        'model_size': MODEL_SIZE,
        'profile': 'custom',
        'dataset_export_dir': str(export_dir),
        'single_cls': False,
        'cuda_visible_devices': gpu,
        'hyperparameters': {**RECIPE, 'model': str(weights)},
        'augmentation': {'enabled': False},
        'mlflow_run_name': run_name,
    }


def check_public_set(export_dir: Path) -> None:
    """The set the fetcher wrote: ``data.yaml`` and the attribution file that proves its licence filter ran."""
    missing = [n for n in ('data.yaml', 'ATTRIBUTION.csv') if not (export_dir / n).is_file()]
    if missing:
        raise ValueError(f'{export_dir} is not the fetched public set (missing {missing})')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def trainer_dirs(script: Path) -> tuple[Path, ...]:
    """Where the trainer modules may be: the image's /app, and the checkout when the script runs from it.

    The image mounts this file alone (``/work/train_plate_detector.py``), so the checkout path exists only
    when the script sits at its place in the repo.
    """
    parents = script.resolve().parents
    if len(parents) > 3:
        return (Path('/app'), parents[3] / 'docker' / 'trainer')
    return (Path('/app'),)


def _trainer_dir() -> Path:
    dirs = trainer_dirs(Path(__file__))
    for d in dirs:
        if (d / 'trainer.py').is_file():
            return d
    raise FileNotFoundError(f'no trainer modules in {dirs}')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        '--dataset',
        required=True,
        type=Path,
        help='The fetched public set (data.yaml, images/, labels/)',
    )
    p.add_argument(
        '--out', required=True, type=Path, help='Run outputs (weights, results.csv, result.json)'
    )
    p.add_argument('--gpu', required=True, help='Host card id, 0 or 2 (never 1)')
    p.add_argument(
        '--weights',
        type=Path,
        default=None,
        help='yolo26n.pt (default: <out>/yolo26n.pt, SHA-256 checked)',
    )
    p.add_argument('--run-name', default=RUN_NAME)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    weights = args.weights or args.out / 'yolo26n.pt'
    if _sha256(weights) != WEIGHTS_SHA256:
        raise SystemExit(f'{weights}: not the registered yolo26n.pt (SHA-256 mismatch)')
    check_public_set(args.dataset)
    raw = build_job_spec(args.dataset, weights, args.gpu, args.run_name)

    # Read at import by the trainer modules: set before they load.
    os.environ['OP_TRAIN_RUNS_ROOT'] = str(args.out / 'runs')
    os.environ['OP_TRAIN_TMP_ROOT'] = str(args.out / 'tmp')
    os.environ.setdefault('OP_TRAIN_GPU_ORDER', args.gpu)
    os.environ['MLFLOW_TRACKING_URI'] = f'file://{args.out / "mlruns"}'  # local store, no server
    sys.path.insert(0, str(_trainer_dir()))

    from job_spec import parse_and_validate_spec
    from job_status import StatusState
    from trainer import run_training
    from ultralytics.utils import SETTINGS

    SETTINGS.update({'mlflow': False})  # the trainer's own callbacks keep the local MLflow record
    spec = parse_and_validate_spec(args.run_name, raw)
    state = StatusState(job_id=spec.job_id, state='starting')
    try:
        run_training(spec, state)
    finally:
        result = {
            'state': state.state,
            'error': state.error,
            'checkpoint_path': state.checkpoint_path,
            'eval': state.eval,
            'seed': state.actual_seed,
            'deterministic': state.actual_deterministic,
        }
        (args.out / 'result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    return 0 if state.state == 'finished' else 1


if __name__ == '__main__':
    sys.exit(main())
