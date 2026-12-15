"""The export job converts an uploaded model with the native converter and places it whole or not at all.

``export/export_worker.py::build_model`` is the job's file work (its database side is in
``tests/models/test_export_handler.py``): the restricted load of a ``.pt``, the conversion in a
subprocess of its own (``weights.yolo convert``, the real one, on tiny synthetic models), the
placement in the model repository and the upload's placement as the stored weights. A model that is
refused leaves the repository and the stored weights as they were.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from yolo_tiny import export_onnx, save, synthetic

from src.domain.job_failure import JobFailedError


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

export_worker = importlib.import_module('export_worker')


def _write_marker(path: str) -> None:
    Path(path).write_text('ran')


class _NotWeights:
    """A pickle that names a function outside the allow-list: loading it would call it."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (_write_marker, (str(self.marker),))


async def _stage(_stage_name: str) -> None:
    return None


def _job(stored: Path, staged: Path | None, *, name: str = 'car') -> dict[str, Any]:
    job: dict[str, Any] = {
        'source_file': str(stored),
        'triton_name': name,
        'model_name': stored.stem,
        'max_batch': 4,
        'auto_load': False,
    }
    if staged is not None:
        job['staged_file'] = str(staged)
    return job


def _build(job: dict[str, Any], models: Path, cancelled: bool = False) -> Any:
    return asyncio.run(
        export_worker.build_model(job, models, cancelled=lambda: cancelled, on_stage=_stage)
    )


@pytest.fixture(scope='module')
def tiny_pt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save(synthetic('yolo26n.yaml'), tmp_path_factory.mktemp('tiny') / 'tiny.pt')


@pytest.fixture(scope='module')
def tiny_onnx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp('tiny_onnx')
    return export_onnx(save(synthetic('yolo11n.yaml'), work / 'tiny.pt'), nms=True)


def test_an_uploaded_pt_becomes_a_verified_pair_with_its_config_and_labels(
    tiny_pt: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.pt'
    staged.write_bytes(tiny_pt.read_bytes())

    built = _build(_job(stored, staged), models)

    assert built is not None
    assert built.version == 1
    assert built.converted.class_names == ('0', '1')
    version = models / 'car' / '1'
    manifest = json.loads((version / 'model.json').read_text())
    assert manifest['verification']['passed'] is True
    assert manifest['task'] == 'detect'
    assert (version / 'model.safetensors').is_file()
    config = (models / 'car' / 'config.pbtxt').read_text()
    assert 'name: "car"' in config
    assert 'max_batch_size: 4' in config
    assert 'dims: [ 3, 64, 64 ]' in config
    assert (models / 'car' / 'labels.txt').read_text() == '0\n1\n'
    assert stored.read_bytes() == tiny_pt.read_bytes()
    assert not staged.exists()


def test_an_uploaded_onnx_export_becomes_a_verified_pair_too(
    tiny_onnx: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'van.onnx', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.onnx'
    staged.write_bytes(tiny_onnx.read_bytes())

    built = _build(_job(stored, staged, name='van'), models)

    assert built is not None
    manifest = json.loads((models / 'van' / '1' / 'model.json').read_text())
    assert manifest['verification']['passed'] is True
    assert manifest['architecture'] == 'yolo11'
    assert stored.is_file()
    assert not staged.exists()


def test_a_re_export_adds_a_version_and_keeps_the_stored_weights(
    tiny_pt: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    stored.write_bytes(tiny_pt.read_bytes())

    first = _build(_job(stored, None), models)
    second = _build(_job(stored, None), models)

    assert (first.version, second.version) == (1, 2)
    assert (models / 'car' / '1' / 'model.json').is_file()
    assert (models / 'car' / '2' / 'model.json').is_file()
    assert stored.is_file()


def test_a_pickle_outside_the_allow_list_is_refused_replaces_nothing_and_is_never_run(
    tmp_path: Path,
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    stored.write_bytes(b'earlier weights')
    staged = tmp_path / '.upload-abc.pt'
    torch.save({'model': _NotWeights(tmp_path / 'marker.txt'), 'pad': torch.zeros(2000)}, staged)

    with pytest.raises(JobFailedError) as refused:
        _build(_job(stored, staged), models)

    assert refused.value.code == 'model_refused'
    assert 'references types outside' in str(refused.value)
    assert not staged.exists()
    assert stored.read_bytes() == b'earlier weights'
    assert not models.exists()
    assert not (tmp_path / 'marker.txt').exists()


@pytest.mark.parametrize('yaml_name', ['yolov10n.yaml', 'yolov9t.yaml'])
def test_a_pt_of_an_unserved_family_is_refused_family_not_served_before_any_conversion(
    tmp_path: Path, yaml_name: str
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    stored.write_bytes(b'earlier weights')
    staged = tmp_path / '.upload-abc.pt'
    save(synthetic(yaml_name), staged)

    with pytest.raises(JobFailedError) as refused:
        _build(_job(stored, staged), models)

    assert refused.value.code == 'family_not_served'
    assert yaml_name.split('n.', maxsplit=1)[0].split('t.', maxsplit=1)[0] in str(refused.value)
    assert 'yolo26' in str(refused.value)
    assert not staged.exists()
    assert stored.read_bytes() == b'earlier weights'
    assert not models.exists()


def test_an_onnx_that_is_not_an_ultralytics_export_is_refused_and_leaves_nothing(
    tmp_path: Path,
) -> None:
    stored, models = tmp_path / 'van.onnx', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.onnx'
    staged.write_bytes(b'not an onnx graph' * 100)

    with pytest.raises(JobFailedError) as refused:
        _build(_job(stored, staged, name='van'), models)

    assert refused.value.code == 'model_refused'
    assert not staged.exists()
    assert not stored.exists()
    assert not models.exists()


def test_a_refused_re_export_removes_no_stored_file(tmp_path: Path) -> None:
    stored = tmp_path / 'car.pt'
    torch.save({'model': _NotWeights(tmp_path / 'marker.txt'), 'pad': torch.zeros(2000)}, stored)

    with pytest.raises(JobFailedError):
        _build(_job(stored, None), tmp_path / 'models')

    assert stored.is_file()


def test_a_cancelled_job_leaves_nothing_behind(tiny_pt: Path, tmp_path: Path) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.pt'
    staged.write_bytes(tiny_pt.read_bytes())

    assert _build(_job(stored, staged), models, cancelled=True) is None

    assert not staged.exists()
    assert not stored.exists()
    assert not models.exists()


def test_the_job_without_its_weights_fails_naming_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='weights not found'):
        _build(_job(tmp_path / 'car.pt', None), tmp_path / 'models')
