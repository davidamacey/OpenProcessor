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
from ultralytics.nn.tasks import ClassificationModel, SegmentationModel
from yolo_tiny import export_onnx, save, synthetic

from src.domain.job_failure import JobFailedError
from src.services.models.engine_build import EngineBuild, EngineBuildFailedError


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
        'served_name': name,
        'model_name': stored.stem,
        'max_batch': 4,
        'auto_load': False,
    }
    if staged is not None:
        job['staged_file'] = str(staged)
    return job


class _Engines:
    """Stands in for ``engine_build.build_model_engines``: records what the repository held when it ran,
    and answers ``built``, ``None`` (cancelled) or raises ``fail``."""

    def __init__(
        self,
        built: EngineBuild | None = None,
        fail: BaseException | None = None,
        *,
        cancel: bool = False,
    ) -> None:
        self.built = None if cancel else built or EngineBuild()
        self.fail = fail
        self.seen: list[list[str]] = []

    async def __call__(self, name: str, models_dir: Path, *, cancelled: Any = None) -> Any:
        self.seen.append(sorted(p.name for p in (models_dir / name).rglob('*') if p.is_file()))
        if self.fail is not None:
            raise self.fail
        return self.built


def _build(
    job: dict[str, Any], models: Path, cancelled: bool = False, engines: _Engines | None = None
) -> Any:
    return asyncio.run(
        export_worker.build_model(
            job,
            models,
            cancelled=lambda: cancelled,
            on_stage=_stage,
            build_engines=engines or _Engines(),
        )
    )


@pytest.fixture(scope='module')
def tiny_pt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save(synthetic('yolo26n.yaml'), tmp_path_factory.mktemp('tiny') / 'tiny.pt')


@pytest.fixture(scope='module')
def tiny_onnx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp('tiny_onnx')
    return export_onnx(save(synthetic('yolo11n.yaml'), work / 'tiny.pt'), nms=True)


@pytest.mark.parametrize(
    ('cfg', 'kind', 'task'),
    [
        ('yolo26n-seg.yaml', SegmentationModel, 'segment'),
        ('yolo26n-cls.yaml', ClassificationModel, 'classify'),
    ],
    ids=['segment', 'classify'],
)
@pytest.mark.parametrize('recorded', [True, False], ids=['task-recorded', 'task-absent'])
def test_a_pt_that_is_not_a_detector_is_refused_as_task_not_served_naming_its_task(
    tmp_path: Path, cfg: str, kind: type, task: str, recorded: bool
) -> None:
    """The task is read from the model's head: a checkpoint need not record one."""
    model = synthetic(cfg, kind=kind, task=task)
    if not recorded:
        del model.task
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    staged = save(model, tmp_path / '.upload-abc.pt')

    with pytest.raises(JobFailedError) as refused:
        _build(_job(stored, staged), models)

    assert refused.value.code == 'task_not_served'
    assert f'{task!r}' in str(refused.value)
    assert "serves 'detect'" in str(refused.value)
    assert not (models / 'car').exists()
    assert not staged.exists()


def test_an_onnx_export_that_is_not_a_detector_is_refused_as_task_not_served(
    tmp_path: Path,
) -> None:
    model = synthetic('yolo26n-seg.yaml', kind=SegmentationModel, task='segment')
    exported = export_onnx(save(model, tmp_path / 'seg.pt'), nms=False)
    stored, models = tmp_path / 'car.onnx', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.onnx'
    staged.write_bytes(exported.read_bytes())

    with pytest.raises(JobFailedError) as refused:
        _build(_job(stored, staged), models)

    assert refused.value.code == 'task_not_served'
    assert "'segment'" in str(refused.value)
    assert not (models / 'car').exists()
    assert not staged.exists()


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
    # the upload is kept as the model's source: its TensorRT engine is built from it
    assert (version / 'source.pt').read_bytes() == tiny_pt.read_bytes()
    assert manifest['source']['url'] == 'upload:car'


def test_the_engines_are_built_for_the_placed_model_before_the_upload_replaces_the_stored_weights(
    tiny_pt: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.pt'
    staged.write_bytes(tiny_pt.read_bytes())
    line = {'model': 'car', 'precision': 'fp16', 'status': 'built', 'key': 'k'}
    engines = _Engines(built=EngineBuild((line,)))

    built = _build(_job(stored, staged), models, engines=engines)

    assert engines.seen == [
        ['config.pbtxt', 'labels.txt', 'model.json', 'model.safetensors', 'source.pt']
    ]
    assert built.engines.statuses == (line,)
    assert built.engines.message is None


@pytest.mark.parametrize(
    ('failure', 'code'),
    [
        (EngineBuildFailedError('fp16: BuildError: no plan'), 'engine_build_failed'),
        (
            export_worker.EngineNeedsUnavailableError('the frame engine did not say'),
            'engine_unavailable',
        ),
    ],
)
def test_an_engine_the_settings_require_that_fails_refuses_the_upload_and_puts_everything_back(
    tiny_pt: Path, tmp_path: Path, failure: BaseException, code: str
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    stored.write_bytes(b'earlier weights')
    staged = tmp_path / '.upload-abc.pt'
    staged.write_bytes(tiny_pt.read_bytes())

    with pytest.raises(JobFailedError) as refused:
        _build(_job(stored, staged), models, engines=_Engines(fail=failure))

    assert refused.value.code == code
    assert str(failure) in str(refused.value)
    assert not (models / 'car').exists()
    assert stored.read_bytes() == b'earlier weights'
    assert not staged.exists()


def test_a_failed_engine_build_of_a_re_export_keeps_the_served_version(
    tiny_pt: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    stored.write_bytes(tiny_pt.read_bytes())
    _build(_job(stored, None), models)
    config = (models / 'car' / 'config.pbtxt').read_bytes()

    with pytest.raises(JobFailedError):
        _build(_job(stored, None), models, engines=_Engines(fail=EngineBuildFailedError('no')))

    assert sorted(p.name for p in (models / 'car').iterdir()) == ['1', 'config.pbtxt', 'labels.txt']
    assert (models / 'car' / 'config.pbtxt').read_bytes() == config


def test_a_job_cancelled_during_the_engine_build_leaves_nothing_behind(
    tiny_pt: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.pt'
    staged.write_bytes(tiny_pt.read_bytes())
    stopped = _Engines(cancel=True)

    assert _build(_job(stored, staged), models, engines=stopped) is None

    assert not (models / 'car').exists()
    assert not stored.exists()
    assert not staged.exists()


def test_a_cancel_that_comes_as_the_last_engine_finishes_places_nothing(
    tiny_pt: Path, tmp_path: Path
) -> None:
    stored, models = tmp_path / 'car.pt', tmp_path / 'models'
    staged = tmp_path / '.upload-abc.pt'
    staged.write_bytes(tiny_pt.read_bytes())
    engines = _Engines()

    built = asyncio.run(
        export_worker.build_model(
            _job(stored, staged),
            models,
            cancelled=lambda: bool(engines.seen),
            on_stage=_stage,
            build_engines=engines,
        )
    )

    assert built is None
    assert engines.seen, 'the engines were built'
    assert not (models / 'car').exists()
    assert not stored.exists()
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
