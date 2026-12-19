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
    FakeRecorder,
    _promoter,
)
from src.services.training.model_promote import ModelPromoter
from src.services.training.promote_errors import EngineBuildError, TritonLoadError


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
        triton_name='op_plan',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=builder,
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
    assert result.triton_loaded is True
    assert result.version == '1'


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
            triton_name='op_build_fails',
            recorder=recorder,
            native_converter=FakeConverter(fail=EngineBuildError('conversion failed')),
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
            triton_name='op_no_plan',
            recorder=FakeRecorder(CLASS_MAP),
            native_converter=silent,
        )
    assert list(scratch_models_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_a_refused_load_of_a_new_model_removes_the_whole_model_folder(
    fake_status: TrainJobStatus, scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refused load used to leave ``config.pbtxt`` and ``labels.txt`` with no version
    directory, a model Triton lists but cannot serve and the API cannot delete."""
    monkeypatch.setattr(
        ModelPromoter, '_trigger_load', AsyncMock(side_effect=TritonLoadError('refused'))
    )
    recorder = FakeRecorder(CLASS_MAP)

    with pytest.raises(TritonLoadError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            triton_name='op_refused',
            recorder=recorder,
            native_converter=FakeConverter(),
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
        ModelPromoter, '_trigger_load', AsyncMock(side_effect=TritonLoadError('refused'))
    )

    with pytest.raises(TritonLoadError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            triton_name='op_leftover',
            recorder=FakeRecorder(CLASS_MAP),
            native_converter=FakeConverter(),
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
        ModelPromoter, '_trigger_load', AsyncMock(side_effect=TritonLoadError('refused'))
    )
    stored = {'original_to_new': {'3': 0}, 'source': 'manifest'}

    with pytest.raises(TritonLoadError):
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            triton_name='op_served',
            recorder=FakeRecorder(CLASS_MAP, class_remap=stored),
            native_converter=FakeConverter(),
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
        triton_name='op_phases',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        on_phase=record_phase,
    )
    assert phases[:3] == ['exporting', 'building', 'loading']
