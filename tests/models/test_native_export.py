"""The converted model of an upload or an export is placed in the repository whole or not at all.

``src/services/models/native_export.py``: the manifest is read and the model refused unless it is
a verified detector; the model-level files and the pair are written, the manifest last; a failure
leaves the repository as it was. The real conversion of a tiny checkpoint is in
``tests/export/test_native_export_job.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src.domain import model_families
from src.domain.job_failure import JobFailedError
from src.services.models import model_folder, native_export


def _manifest(**changes: Any) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        'architecture': 'yolo26',
        'task': 'detect',
        'input_shape': [3, 64, 64],
        'class_names': ['car', 'bus'],
        'verification': {'passed': True},
    }
    manifest.update(changes)
    return manifest


def _built(tmp_path: Path, **changes: Any) -> Path:
    folder = tmp_path / 'scratch'
    folder.mkdir(exist_ok=True)
    (folder / 'model.safetensors').write_bytes(b'weights')
    (folder / 'model.json').write_text(json.dumps(_manifest(**changes)), encoding='utf-8')
    (folder / 'source.pt').write_bytes(b'checkpoint')
    return folder


def _install(built: Path, model_dir: Path, *, version: int = 1, max_batch: int = 8) -> None:
    converted = native_export.read_converted(built)
    native_export.install(
        built, model_dir, name='car', version=version, max_batch=max_batch, converted=converted
    )


def test_a_verified_detector_is_placed_with_its_config_and_labels(tmp_path: Path) -> None:
    model_dir = tmp_path / 'models' / 'car'

    _install(_built(tmp_path), model_dir)

    assert (model_dir / '1' / 'model.safetensors').read_bytes() == b'weights'
    assert (model_dir / '1' / 'source.pt').read_bytes() == b'checkpoint'
    assert json.loads((model_dir / '1' / 'model.json').read_text())['task'] == 'detect'
    config = (model_dir / 'config.pbtxt').read_text()
    assert 'name: "car"' in config
    assert 'max_batch_size: 8' in config
    assert 'dims: [ 3, 64, 64 ]' in config
    assert (model_dir / 'labels.txt').read_text() == 'car\nbus\n'
    assert [p.name for p in (model_dir / '1').iterdir() if p.name.startswith('.')] == []


def test_the_manifest_is_the_last_file_placed(tmp_path: Path, monkeypatch) -> None:
    placed: list[str] = []
    real = shutil.copyfile

    def spy(src: Any, dst: Any, **kw: Any) -> Any:
        placed.append(Path(src).name)
        return real(src, dst, **kw)

    monkeypatch.setattr(shutil, 'copyfile', spy)

    _install(_built(tmp_path), tmp_path / 'models' / 'car')

    assert placed == ['source.pt', 'model.safetensors', 'model.json']


def test_a_converted_folder_that_keeps_no_source_is_refused_and_leaves_nothing(
    tmp_path: Path,
) -> None:
    """The kept checkpoint is what the model's TensorRT engine is built from: without it no engine could ever be
    built, so the model is not placed."""
    built = _built(tmp_path)
    (built / 'source.pt').unlink()
    model_dir = tmp_path / 'models' / 'car'

    with pytest.raises(FileNotFoundError, match=r'keeps no source\.pt or source\.onnx'):
        _install(built, model_dir)

    assert not model_dir.exists()


@pytest.mark.parametrize(
    ('changes', 'why'),
    [
        ({'verification': {'passed': False}}, 'did not pass verification'),
        ({'verification': {}}, 'did not pass verification'),
        ({'input_shape': [3, 64, 32]}, 'square'),
        ({'class_names': []}, 'no class names'),
    ],
    ids=['failed', 'no-verdict', 'not-square', 'no-classes'],
)
def test_a_model_that_is_not_a_verified_detector_is_refused_and_leaves_nothing(
    tmp_path: Path, changes: dict[str, Any], why: str
) -> None:
    model_dir = tmp_path / 'models' / 'car'

    with pytest.raises(JobFailedError, match=why) as refused:
        _install(_built(tmp_path, **changes), model_dir)

    assert refused.value.code == 'model_refused'
    assert not model_dir.exists()


@pytest.mark.parametrize('task', ['segment', 'classify'])
def test_a_converted_model_that_is_not_a_detector_is_refused_as_task_not_served(
    tmp_path: Path, task: str
) -> None:
    model_dir = tmp_path / 'models' / 'car'

    with pytest.raises(JobFailedError, match=f'{task!r}') as refused:
        _install(_built(tmp_path, task=task), model_dir)

    assert refused.value.code == 'task_not_served'
    assert not model_dir.exists()


def test_the_task_of_a_verified_detector_is_read_from_its_manifest(tmp_path: Path) -> None:
    assert native_export.read_converted(_built(tmp_path)).task == 'detect'


@pytest.mark.parametrize(
    'architecture', ['yolov3', 'yolov6', 'yolov9', 'yolov10', 'yolo12', 'rtdetr', 'None', '']
)
def test_a_family_the_engine_has_no_template_for_is_refused_and_nothing_is_placed(
    tmp_path: Path, architecture: str
) -> None:
    model_dir = tmp_path / 'models' / 'car'

    with pytest.raises(JobFailedError, match='served') as refused:
        _install(_built(tmp_path, architecture=architecture), model_dir)

    assert refused.value.code == 'family_not_served'
    assert 'yolo26' in str(refused.value), 'the words name the served list'
    assert not model_dir.exists()


@pytest.mark.parametrize('architecture', model_families.SERVED_ARCHITECTURES)
def test_every_served_architecture_is_placed(tmp_path: Path, architecture: str) -> None:
    _install(_built(tmp_path, architecture=architecture), tmp_path / 'models' / 'car')

    assert (tmp_path / 'models' / 'car' / '1' / 'model.json').is_file()


@pytest.mark.parametrize(
    ('names', 'offending'),
    [
        (['car', 'Car'], 'Car'),
        (['traffic light', 'traffic_light'], 'traffic_light'),
        (['car', 'bus\n'], 'bus\n'),
        (['car', ''], ''),
        (['car', ' bus'], ' bus'),
        (['car', 'bus '], 'bus '),
        (['car', '...'], '...'),
        (['car', '\u8f66'], '\u8f66'),
        (['car', 'bu\x00s'], 'bu\x00s'),
    ],
    ids=[
        'case',
        'slug',
        'newline',
        'empty',
        'lead-space',
        'trail-space',
        'no-slug',
        'non-latin',
        'control',
    ],
)
def test_class_names_that_break_labels_or_fold_together_are_refused_and_listed(
    tmp_path: Path, names: list[str], offending: str
) -> None:
    model_dir = tmp_path / 'models' / 'car'

    with pytest.raises(JobFailedError) as refused:
        _install(_built(tmp_path, class_names=names), model_dir)

    assert refused.value.code == 'class_names_invalid'
    assert repr(offending) in str(refused.value)
    assert not model_dir.exists()


def test_distinct_class_names_with_odd_but_valid_text_are_kept(tmp_path: Path) -> None:
    model_dir = tmp_path / 'models' / 'car'

    _install(_built(tmp_path, class_names=['traffic light', 'stop-sign', '3d_car']), model_dir)

    assert (model_dir / 'labels.txt').read_text() == 'traffic light\nstop-sign\n3d_car\n'


def test_a_missing_manifest_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / 'scratch'
    empty.mkdir()

    with pytest.raises(JobFailedError, match=r'no readable model\.json'):
        native_export.read_converted(empty)


def test_a_second_export_is_a_new_version_beside_the_served_one(tmp_path: Path) -> None:
    model_dir = tmp_path / 'models' / 'car'
    _install(_built(tmp_path), model_dir)

    assert model_folder.next_version(model_dir) == 2
    _install(_built(tmp_path, class_names=['car', 'bus', 'van']), model_dir, version=2, max_batch=4)

    assert model_folder.existing_versions(model_dir) == [1, 2]
    assert 'max_batch_size: 4' in (model_dir / 'config.pbtxt').read_text()
    assert (model_dir / 'labels.txt').read_text() == 'car\nbus\nvan\n'


def test_a_failed_first_placement_leaves_no_folder(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / 'models' / 'car'
    real = shutil.copyfile

    def fail_on_manifest(src: Any, dst: Any, **kw: Any) -> Any:
        if Path(src).name == 'model.json':
            raise OSError('disk full')
        return real(src, dst, **kw)

    monkeypatch.setattr(shutil, 'copyfile', fail_on_manifest)

    with pytest.raises(OSError, match='disk full'):
        _install(_built(tmp_path), model_dir)

    assert not model_dir.exists()


def test_a_failed_second_placement_keeps_the_served_version_and_its_files(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / 'models' / 'car'
    _install(_built(tmp_path), model_dir)
    served = {p: p.read_bytes() for p in model_dir.rglob('*') if p.is_file()}
    real = shutil.copyfile

    def fail_on_manifest(src: Any, dst: Any, **kw: Any) -> Any:
        if Path(src).name == 'model.json':
            raise OSError('disk full')
        return real(src, dst, **kw)

    monkeypatch.setattr(shutil, 'copyfile', fail_on_manifest)

    with pytest.raises(OSError, match='disk full'):
        _install(_built(tmp_path, class_names=['x', 'y', 'z']), model_dir, version=2, max_batch=2)

    assert {p: p.read_bytes() for p in model_dir.rglob('*') if p.is_file()} == served
