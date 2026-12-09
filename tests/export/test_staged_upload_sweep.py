"""The export job removes the staged uploads no job will place, and only those.

An upload stays under ``.upload-*.pt`` (or ``.onnx``) until its job places it. A job cancelled while queued, failed
or lost leaves that file; the next export job sweeps it. A placed ``{name}.pt`` is never touched.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

export_worker = importlib.import_module('export_worker')

NOW = 1_000_000.0
BOUND = 3600.0


def _file(directory: Path, name: str, age_s: float) -> Path:
    path = directory / name
    path.write_bytes(b'x')
    os.utime(path, (NOW - age_s, NOW - age_s))
    return path


def _sweep(directory: Path, in_use: set[str]) -> list[Path]:
    return export_worker.sweep_staged_uploads(directory, in_use, older_than_s=BOUND, now=NOW)


def test_an_old_staged_upload_of_no_active_job_is_removed(tmp_path: Path) -> None:
    stale = _file(tmp_path, '.upload-abc.pt', BOUND + 1)
    assert _sweep(tmp_path, set()) == [stale]
    assert not stale.exists()


def test_a_staged_upload_of_an_active_job_stays(tmp_path: Path) -> None:
    held = _file(tmp_path, '.upload-abc.pt', BOUND * 5)
    assert _sweep(tmp_path, {str(held)}) == []
    assert held.exists()


def test_a_young_staged_upload_stays(tmp_path: Path) -> None:
    young = _file(tmp_path, '.upload-abc.pt', BOUND - 1)
    assert _sweep(tmp_path, set()) == []
    assert young.exists()


def test_a_placed_model_file_is_never_touched(tmp_path: Path) -> None:
    placed = _file(tmp_path, 'car.pt', BOUND * 100)
    hidden = _file(tmp_path, '.upload-notes.txt', BOUND * 100)
    assert _sweep(tmp_path, set()) == []
    assert placed.exists()
    assert hidden.exists()


def test_a_staged_onnx_upload_is_swept_like_a_pt(tmp_path: Path) -> None:
    stale = _file(tmp_path, '.upload-abc.onnx', BOUND + 1)
    assert _sweep(tmp_path, set()) == [stale]
    assert not stale.exists()
