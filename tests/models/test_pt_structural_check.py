"""The routes check an uploaded ``.pt`` with the standard library only; the restricted load is the job's.

A ``torch.save`` file is a zip archive with one ``<archive>/data.pkl`` member
(https://pytorch.org/docs/stable/notes/serialization.html), so the API can refuse a renamed text
file or a corrupt archive without importing torch or Ultralytics.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src.services.models import model_export
from src.services.models.model_export import check_pt_structure, stage_uploaded_file


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, 'w') as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _checkpoint(path: Path) -> Path:
    return _zip(path, {'archive/data.pkl': b'p' * 1200, 'archive/version': b'3\n'})


def test_a_torch_save_file_passes(tmp_path: Path) -> None:
    torch = pytest.importorskip('torch')
    path = tmp_path / 'real.pt'
    torch.save({'w': torch.zeros(2000)}, path)

    assert check_pt_structure(path) is None


def test_a_zip_with_one_data_pkl_passes(tmp_path: Path) -> None:
    assert check_pt_structure(_checkpoint(tmp_path / 'ok.pt')) is None


def test_a_renamed_text_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'notes.pt'
    path.write_text('hello ' * 400)

    assert 'zip archive' in str(check_pt_structure(path))


def test_a_zip_without_data_pkl_is_refused(tmp_path: Path) -> None:
    path = _zip(tmp_path / 'nodata.pt', {'archive/other.bin': b'x' * 2000})

    assert 'data.pkl' in str(check_pt_structure(path))


def test_a_zip_with_two_data_pkl_members_is_refused(tmp_path: Path) -> None:
    path = _zip(tmp_path / 'two.pt', {'a/data.pkl': b'x' * 2000, 'b/data.pkl': b'y' * 2000})

    assert 'data.pkl' in str(check_pt_structure(path))


def test_a_file_under_the_size_bound_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'small.pt'
    path.write_bytes(b'x' * 999)

    assert 'too small' in str(check_pt_structure(path))


def test_a_file_over_the_size_bound_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _checkpoint(tmp_path / 'big.pt')
    monkeypatch.setattr(model_export, 'MAX_PT_BYTES', path.stat().st_size - 1)

    assert 'too large' in str(check_pt_structure(path))


def test_staging_a_non_structural_upload_raises_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_export, 'PYTORCH_MODELS_DIR', tmp_path)

    with pytest.raises(ValueError, match='zip archive'):
        asyncio.run(stage_uploaded_file(b'x' * 2000, 'car', '.pt'))
    assert list(tmp_path.iterdir()) == []


def test_staging_a_structural_upload_keeps_it_beside_the_final_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_export, 'PYTORCH_MODELS_DIR', tmp_path)
    content = _checkpoint(tmp_path / 'src.pt').read_bytes()

    staged = asyncio.run(stage_uploaded_file(content, 'car', '.pt'))

    assert staged.final_path == tmp_path / 'car.pt'
    assert staged.path.name.startswith('.upload-')
    assert not staged.final_path.exists()


def test_the_structural_check_imports_no_torch_or_ultralytics() -> None:
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['ultralytics'] = None; "
        'import src.services.models.model_export as m; '
        'import src.routers.models_export'
    )
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
