"""promote() serves a converted model: the conversion runs first, the version directory is placed
only once the converted model exists, and a promote that cannot complete leaves no model folder behind.

The conversion runs in the export image (``export/promote_tasks.py``) and is faked here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from curation.model_promote._helpers import (
    CLASS_MAP,
    WEIGHTS_BYTES,
    FakeConverter,
    FakeEngines,
    FakeRecorder,
    _promoter,
)
from src.services.models.engine_build import EngineBuild, EngineBuildFailedError
from src.services.training.model_promote import ModelPromoter
from src.services.training.promote_errors import EngineBuildError, ModelLoadError


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.training.job_models import TrainJobStatus


@pytest.mark.asyncio
async def test_promote_places_the_converted_model_with_a_fused_detector_config(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))
    builder = FakeConverter(models_dir=scratch_models_dir)

    result = await _promoter(scratch_models_dir).promote(
        status=fake_status,
        served_name='op_plan',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=builder,
        engine_builder=FakeEngines(),
        max_batch_size=4,
        input_size=512,
    )

    model_dir = scratch_models_dir / 'op_plan'
    assert (model_dir / '1' / 'model.safetensors').read_bytes() == WEIGHTS_BYTES
    assert sorted(p.name for p in (model_dir / '1').iterdir()) == [
        'model.json',
        'model.safetensors',
        'source.pt',
    ]
    config = (model_dir / 'config.pbtxt').read_text()
    assert 'onnxruntime' not in config
    assert 'dims: [ 3, 512, 512 ]' in config
    assert 'max_batch_size: 4' in config
    [call] = builder.calls
    assert call['checkpoint'].name == 'best.pt'
    assert (call['name'], call['version']) == ('op_plan', 1)
    # The conversion ran before anything was placed in the model repository.
    assert builder.repo_during_build == []
    assert result.frame_engine_loaded is True
    assert result.version == '1'


@pytest.mark.asyncio
async def test_the_engines_are_built_from_the_kept_checkpoint_after_the_config_and_before_the_load(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner decision 18 Dec: a promoted model gets its TensorRT engines through the script the product's
    models use; it reads the model's config (shapes, batch) and its kept checkpoint, and the load comes after."""
    engines = FakeEngines()
    order: list[str] = []

    async def load(_self: ModelPromoter, _name: str) -> bool:
        order.append(f'load after {len(engines.calls)} build(s)')
        return True

    monkeypatch.setattr(ModelPromoter, '_trigger_load', load)
    await _promoter(scratch_models_dir).promote(
        status=fake_status,
        served_name='op_engines',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=engines,
    )

    assert engines.calls == [
        {
            'name': 'op_engines',
            'models_dir': scratch_models_dir,
            'config': True,
            'source': ['1/source.pt'],
        }
    ]
    assert order == ['load after 1 build(s)']


@pytest.mark.asyncio
async def test_an_engine_the_settings_require_that_fails_fails_the_promote_and_puts_the_repository_back(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = AsyncMock(return_value=True)
    monkeypatch.setattr(ModelPromoter, '_trigger_load', load)
    recorder = FakeRecorder(CLASS_MAP)
    failing = FakeEngines(fail=EngineBuildFailedError('fp16: BuildError: no plan'))

    with pytest.raises(EngineBuildError, match='fp16: BuildError: no plan') as refused:
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='op_engine_fails',
            recorder=recorder,
            native_converter=FakeConverter(),
            engine_builder=failing,
        )

    assert refused.value.status_code == 502
    assert not (scratch_models_dir / 'op_engine_fails').exists()
    assert recorder.withdrawn
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_engine_auto_only_prefers_that_was_not_built_is_said_in_the_result(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))
    status = {
        'model': 'op_rust',
        'precision': 'fp16',
        'status': 'failed',
        'reason': 'BuildError: x',
    }
    result = await _promoter(scratch_models_dir).promote(
        status=fake_status,
        served_name='op_rust',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(built=EngineBuild((status,))),
    )
    assert result.engine_message is not None
    assert 'serves the model on rust' in result.engine_message
    assert 'fp16: BuildError: x' in result.engine_message
    assert (scratch_models_dir / 'op_rust' / '1' / 'model.json').is_file()


@pytest.mark.asyncio
async def test_a_failed_conversion_leaves_no_model_folder_and_records_nothing(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = AsyncMock(return_value=True)
    monkeypatch.setattr(ModelPromoter, '_trigger_load', load)
    recorder = FakeRecorder(CLASS_MAP)

    with pytest.raises(EngineBuildError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='op_build_fails',
            recorder=recorder,
            native_converter=FakeConverter(fail=EngineBuildError('conversion failed')),
            engine_builder=FakeEngines(),
        )

    assert list(scratch_models_dir.iterdir()) == []
    assert recorder.recorded == []
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_conversion_that_writes_no_model_fails_closed(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))

    async def silent(*_args: object, **_kwargs: object) -> None:
        return None

    with pytest.raises(EngineBuildError, match=r'no model\.json'):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='op_no_plan',
            recorder=FakeRecorder(CLASS_MAP),
            native_converter=silent,
            engine_builder=FakeEngines(),
        )
    assert list(scratch_models_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_a_refused_load_of_a_new_model_removes_the_whole_model_folder(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refused load used to leave ``config.pbtxt`` and ``labels.txt`` with no version
    directory, a model the frame engine lists but cannot serve and the API cannot delete."""
    monkeypatch.setattr(
        ModelPromoter, '_trigger_load', AsyncMock(side_effect=ModelLoadError('refused'))
    )
    recorder = FakeRecorder(CLASS_MAP)

    with pytest.raises(ModelLoadError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='op_refused',
            recorder=recorder,
            native_converter=FakeConverter(),
            engine_builder=FakeEngines(),
        )

    assert not (scratch_models_dir / 'op_refused').exists()
    assert recorder.withdrawn == 1


@pytest.mark.asyncio
async def test_a_leftover_config_only_folder_is_replaced_and_removed_on_failure(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder an earlier failed promote left (config, no version) never survives a promote."""
    leftover = scratch_models_dir / 'op_leftover'
    leftover.mkdir()
    (leftover / 'config.pbtxt').write_text('backend: "onnxruntime"\n')
    monkeypatch.setattr(
        ModelPromoter, '_trigger_load', AsyncMock(side_effect=ModelLoadError('refused'))
    )

    with pytest.raises(ModelLoadError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='op_leftover',
            recorder=FakeRecorder(CLASS_MAP),
            native_converter=FakeConverter(),
            engine_builder=FakeEngines(),
        )
    assert not leftover.exists()


@pytest.mark.asyncio
async def test_a_failed_re_promote_restores_the_served_versions_files(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = scratch_models_dir / 'op_served'
    (model_dir / '1').mkdir(parents=True)
    (model_dir / '1' / 'model.safetensors').write_bytes(b'V1-PLAN')
    (model_dir / 'config.pbtxt').write_text('# v1 config')
    (model_dir / 'labels.txt').write_text('old_a\nold_b\n')
    monkeypatch.setattr(
        ModelPromoter, '_trigger_load', AsyncMock(side_effect=ModelLoadError('refused'))
    )
    stored = {'original_to_new': {'3': 0}, 'source': 'manifest'}

    with pytest.raises(ModelLoadError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='op_served',
            recorder=FakeRecorder(CLASS_MAP, class_remap=stored),
            native_converter=FakeConverter(),
            engine_builder=FakeEngines(),
            overwrite=True,
        )

    assert sorted(p.name for p in model_dir.iterdir()) == ['1', 'config.pbtxt', 'labels.txt']
    assert (model_dir / '1' / 'model.safetensors').read_bytes() == b'V1-PLAN'
    assert (model_dir / 'config.pbtxt').read_text() == '# v1 config'
    assert (model_dir / 'labels.txt').read_text() == 'old_a\nold_b\n'


@pytest.mark.asyncio
async def test_phases_run_in_the_order_the_work_happens(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))
    monkeypatch.setattr(ModelPromoter, '_warm_up', AsyncMock(return_value=True))
    phases: list[str] = []

    async def record_phase(phase: str) -> None:
        phases.append(phase)

    await _promoter(scratch_models_dir).promote(
        status=fake_status,
        served_name='op_phases',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(),
        on_phase=record_phase,
    )
    assert phases[:3] == ['exporting', 'building', 'loading']
