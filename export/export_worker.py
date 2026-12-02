"""What an export job runs: the export subprocess command and the engines it produces.

The Celery handler of the ``gpu_export`` queue is ``export/export_tasks.py``. Every head kind goes
through the one script ``export/ultralytics_export.py``; the head kind only decides the name of the
engine it builds (``src/domain/model_families.py::engine_name``).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from src.domain.job_failure import JobFailedError
from src.domain.model_families import HEAD_KINDS, engine_name
from src.services.models.model_export import StagedUpload, validate_pytorch_model


EXPORT_DIR = Path(__file__).resolve().parent
APP_DIR = EXPORT_DIR.parent
EXPORT_SCRIPT = EXPORT_DIR / 'ultralytics_export.py'


def validated_job(job: dict[str, Any]) -> dict[str, Any]:
    """The job's params with the model facts of the restricted load, and an upload placed.

    The ``validating`` stage of the job. It loads the staged upload (``staged_file``) or, for a
    re-export, the stored ``pt_file`` with ``validate_pytorch_model``; the head kind, class count
    and class names come from that load. An upload replaces the stored weights only after the
    load accepted it, so a refused upload leaves the earlier file in place. A refused or unreadable
    staged file is removed, a stored file never.

    Raises:
        FileNotFoundError: the weights are not there.
        JobFailedError: the load refused the file (code ``model_refused``).
    """
    stored = Path(job['pt_file'])
    staged = job.get('staged_file')
    upload = StagedUpload(Path(staged), stored) if staged else None
    source = upload.path if upload else stored
    if not source.is_file():
        raise FileNotFoundError(f'weights not found: {source}')
    try:
        is_valid, message, info = validate_pytorch_model(source)
        if not is_valid:
            raise JobFailedError('model_refused', message)
    except BaseException:
        if upload:
            upload.discard()
        raise
    if upload:
        upload.place()
    return {
        **{key: value for key, value in job.items() if key != 'staged_file'},
        'head_kind': info['head_kind'],
        'num_classes': info['num_classes'],
        'class_names': list(info['class_names']),
    }


STAGED_UPLOAD_GLOB = '.upload-*.pt'
STAGED_UPLOAD_MAX_AGE_S = 6 * 3600.0


def sweep_staged_uploads(
    directory: Path,
    in_use: set[str],
    *,
    older_than_s: float = STAGED_UPLOAD_MAX_AGE_S,
    now: float | None = None,
) -> list[Path]:
    """Remove the staged uploads in ``directory`` no active job will place; the paths removed.

    A job cancelled while queued, failed or lost leaves its ``.upload-*.pt``. ``in_use`` holds the
    ``staged_file`` of every active ``model_export`` job; a file younger than the bound may belong
    to an upload whose job row is not committed yet. Only the staged name is matched, so a placed
    ``{name}.pt`` is never touched.
    """
    cutoff = (time.time() if now is None else now) - older_than_s
    removed: list[Path] = []
    for path in sorted(directory.glob(STAGED_UPLOAD_GLOB)):
        if str(path) in in_use or not path.is_file() or path.stat().st_mtime > cutoff:
            continue
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed


def _head_kind(job: dict[str, Any]) -> str:
    """The job's head kind. A job queued before head kinds existed carries none: fail closed."""
    kind = job.get('head_kind')
    if kind not in HEAD_KINDS:
        raise ValueError(
            'this export job has no head kind (it was queued by an older version): '
            're-upload the model'
        )
    return str(kind)


def build_command(job: dict[str, Any]) -> list[str]:
    """The export subprocess for a job. The script writes labels and ``config.pbtxt`` itself and,
    for a re-export, replaces a differing config: the config must match the engine it serves."""
    _head_kind(job)
    return [
        sys.executable,
        str(EXPORT_SCRIPT),
        '--custom-model',
        f'{job["pt_file"]}:{job["triton_name"]}:{job["max_batch"]}',
        '--formats',
        *job['formats'],
        '--overwrite-config',
    ]


def engines_to_load(job: dict[str, Any]) -> list[str]:
    """The Triton models the job builds: one engine for ``trt`` or ``all``, none for ``onnx``."""
    kind = _head_kind(job)
    formats = job['formats']
    if 'trt' in formats or 'all' in formats:
        return [engine_name(job['triton_name'], kind)]
    return []
