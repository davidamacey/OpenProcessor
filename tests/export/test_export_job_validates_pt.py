"""The export job runs the restricted load of a ``.pt`` and takes the model facts from it.

The routes only check the structure (``tests/models/test_pt_structural_check.py``); the job's
``validating`` stage loads the staged upload (or the stored file of a re-export) with
``validate_pytorch_model``, fills ``head_kind``, ``num_classes`` and ``class_names`` from it and
only then places an upload, so a refused upload replaces nothing. The database side of the
handler is in ``tests/models/test_export_handler.py``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

from src.domain.job_failure import JobFailedError


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

export_worker = importlib.import_module('export_worker')

torch = pytest.importorskip('torch')
pytest.importorskip('ultralytics')


def _write_marker(path: str) -> None:
    Path(path).write_text('ran')


class _NotWeights:
    """A pickle that names a function outside the allow-list: loading it would call it."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (_write_marker, (str(self.marker),))


def _foreign(path: Path, marker: Path) -> Path:
    torch.save({'model': _NotWeights(marker), 'pad': torch.zeros(2000)}, path)
    return path


def _yolo(path: Path) -> Path:
    from ultralytics import YOLO

    YOLO('yolo11n.yaml').save(str(path))
    return path


def _job(stored: Path, staged: Path | None) -> dict[str, Any]:
    job: dict[str, Any] = {
        'pt_file': str(stored),
        'triton_name': stored.stem,
        'model_name': stored.stem,
        'max_batch': 8,
        'formats': ['trt'],
        'auto_load': False,
    }
    if staged is not None:
        job['staged_file'] = str(staged)
    return job


def test_a_refused_upload_is_removed_and_replaces_nothing(tmp_path: Path) -> None:
    stored = tmp_path / 'car.pt'
    stored.write_bytes(b'earlier weights')
    staged = _foreign(tmp_path / '.upload-abc.pt', tmp_path / 'marker.txt')

    with pytest.raises(JobFailedError) as refused:
        export_worker.validated_job(_job(stored, staged))

    assert 'references types outside' in str(refused.value)
    assert refused.value.code == 'model_refused'
    assert not staged.exists()
    assert stored.read_bytes() == b'earlier weights'
    assert not (tmp_path / 'marker.txt').exists(), 'the pickle was never run'


def test_a_refused_re_export_removes_no_stored_file(tmp_path: Path) -> None:
    stored = _foreign(tmp_path / 'car.pt', tmp_path / 'marker.txt')

    with pytest.raises(JobFailedError):
        export_worker.validated_job(_job(stored, None))

    assert stored.is_file()


def test_a_valid_upload_fills_the_model_facts_and_is_placed(tmp_path: Path) -> None:
    stored = tmp_path / 'car.pt'
    stored.write_bytes(b'earlier weights')
    staged = _yolo(tmp_path / '.upload-abc.pt')
    weights = staged.read_bytes()

    job = export_worker.validated_job(_job(stored, staged))

    assert job['head_kind'] == 'nms'
    assert job['num_classes'] == 80
    assert len(job['class_names']) == 80
    assert stored.read_bytes() == weights
    assert not staged.exists()
    assert export_worker.engines_to_load(job) == ['car_trt_end2end']


def test_a_valid_re_export_reads_the_stored_file_and_keeps_it(tmp_path: Path) -> None:
    stored = _yolo(tmp_path / 'car.pt')

    job = export_worker.validated_job(_job(stored, None))

    assert (job['head_kind'], job['num_classes']) == ('nms', 80)
    assert stored.is_file()


def test_the_job_without_its_weights_fails_naming_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='weights not found'):
        export_worker.validated_job(_job(tmp_path / 'car.pt', None))
