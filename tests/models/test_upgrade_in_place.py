"""The 0.8.0 upgrade puts the converted weights into the version folder that holds a 0.7.0 engine.

``model_folder.place_native_over`` (``src/services/models/model_folder.py``): the version number stays, so
the ``promotions`` and ``models`` rows that name it stay true; the old engine file is not touched; the
manifest is the last file placed; a failure leaves the folder as it was.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.services.models import model_folder


if TYPE_CHECKING:
    from pathlib import Path


def _built(tmp_path: Path) -> Path:
    folder = tmp_path / 'scratch'
    folder.mkdir(exist_ok=True)
    (folder / model_folder.WEIGHTS_FILE).write_bytes(b'weights')
    (folder / model_folder.MANIFEST_FILE).write_text('{}', encoding='utf-8')
    (folder / 'source.pt').write_bytes(b'checkpoint')
    return folder


def _legacy(tmp_path: Path) -> Path:
    version = tmp_path / 'models' / 'car' / '1'
    version.mkdir(parents=True)
    (version / 'model.plan').write_bytes(b'engine-0.7.0')
    return version


def test_the_pair_lands_beside_the_old_engine_which_stays(tmp_path: Path) -> None:
    version = _legacy(tmp_path)
    model_folder.place_native_over(_built(tmp_path), version)
    assert model_folder.is_native_model(version)
    assert (version / 'model.plan').read_bytes() == b'engine-0.7.0'
    assert sorted(p.name for p in version.iterdir()) == [
        'model.json',
        'model.plan',
        'model.safetensors',
        'source.pt',
    ]


def test_the_manifest_is_the_last_file_placed(tmp_path: Path, monkeypatch) -> None:
    version = _legacy(tmp_path)
    seen: list[bool] = []
    real = model_folder.shutil.copyfile

    def copy(src, dst):  # test double with the stdlib signature
        seen.append((version / model_folder.MANIFEST_FILE).exists())
        return real(src, dst)

    monkeypatch.setattr(model_folder.shutil, 'copyfile', copy)
    model_folder.place_native_over(_built(tmp_path), version)
    assert seen == [False, False, False]


def test_a_failure_leaves_the_folder_as_it_was(tmp_path: Path, monkeypatch) -> None:
    version = _legacy(tmp_path)
    built = _built(tmp_path)
    real = model_folder.shutil.copyfile

    def copy(src, dst):  # test double with the stdlib signature
        if str(src).endswith(model_folder.MANIFEST_FILE):
            raise OSError('disk full')
        return real(src, dst)

    monkeypatch.setattr(model_folder.shutil, 'copyfile', copy)
    with pytest.raises(OSError, match='disk full'):
        model_folder.place_native_over(built, version)
    assert [p.name for p in version.iterdir()] == ['model.plan']
    assert (version / 'model.plan').read_bytes() == b'engine-0.7.0'


def test_a_folder_that_is_not_there_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        model_folder.place_native_over(_built(tmp_path), tmp_path / 'models' / 'car' / '1')


def test_a_version_that_is_already_native_is_refused(tmp_path: Path) -> None:
    version = _legacy(tmp_path)
    model_folder.place_native_over(_built(tmp_path), version)
    with pytest.raises(FileExistsError):
        model_folder.place_native_over(_built(tmp_path), version)
