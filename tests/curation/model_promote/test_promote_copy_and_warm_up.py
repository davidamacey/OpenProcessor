"""promote(): copy-before-delete, version numbering, cold-start flag and warm-up."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from curation.model_promote._helpers import (
    CLASS_MAP,
    WEIGHTS_BYTES,
    FakeConverter,
    FakeEngineControl,
    FakeEngines,
    FakeRecorder,
    _promoter,
)
from src.services.training.model_promote import ModelPromoter
from src.services.training.promote_errors import ModelNameConflictError


if TYPE_CHECKING:
    from src.services.training.job_models import TrainJobStatus


# =============================================================================
# test_promote_does_not_rmtree_before_copy
# =============================================================================


@pytest.mark.asyncio
async def test_promote_does_not_rmtree_before_copy(
    fake_status: TrainJobStatus,
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before the fix: `shutil.rmtree(model_dir)` ran unconditionally before
    the copy, gated only on `overwrite`. A successful promote over an
    existing model must never delete anything — old version 1 must survive
    untouched and a new version 2 must appear alongside it."""
    served_name = 'op_smoke_v1'
    model_dir = scratch_models_dir / served_name
    v1 = model_dir / '1'
    v1.mkdir(parents=True)
    (v1 / 'model.onnx').write_bytes(b'ORIGINAL-V1-WEIGHTS')
    (model_dir / 'config.pbtxt').write_text('# original config')

    rmtree_calls: list[Path] = []
    import shutil as shutil_mod

    real_rmtree = shutil_mod.rmtree

    def _tracking_rmtree(path: Any, *args: Any, **kwargs: Any) -> Any:
        # Only the model repository is the test's concern: the engine build's scratch directory is
        # removed through shutil.rmtree too on CPython releases that look it up at call time.
        if Path(path).is_relative_to(scratch_models_dir):
            rmtree_calls.append(Path(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr('src.services.training.model_promote.shutil.rmtree', _tracking_rmtree)
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))

    promoter = _promoter(scratch_models_dir)
    result = await promoter.promote(
        status=fake_status,
        served_name=served_name,
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(),
        overwrite=True,
    )

    assert rmtree_calls == [], f'rmtree must never run on a successful promote: {rmtree_calls}'
    assert (v1 / 'model.onnx').read_bytes() == b'ORIGINAL-V1-WEIGHTS', (
        'the old version must survive completely untouched'
    )
    assert result.version == '2'
    assert (model_dir / '2' / 'model.safetensors').read_bytes() == WEIGHTS_BYTES
    # the engine was built from the trainer's own best.onnx, which stays where it was
    assert fake_status.checkpoint_path is not None
    assert result.onnx_path == str(Path(fake_status.checkpoint_path).with_suffix('.onnx'))
    assert 'TYPE_UINT8' in (model_dir / 'config.pbtxt').read_text()


@pytest.mark.asyncio
async def test_promote_fresh_model_uses_version_1(
    fake_status: TrainJobStatus,
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A brand-new model name (no existing versions) still gets version 1,
    same as before — the fix only changes the *existing model* path."""
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))
    promoter = _promoter(scratch_models_dir)
    result = await promoter.promote(
        status=fake_status,
        served_name='op_smoke_v1',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(),
    )
    assert result.version == '1'
    assert (scratch_models_dir / 'op_smoke_v1' / '1' / 'model.safetensors').is_file()


@pytest.mark.asyncio
async def test_promote_result_flags_cold_start(
    fake_status: TrainJobStatus,
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a completed warm-up the result says the first inference may be slow."""
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))
    promoter = _promoter(scratch_models_dir)
    result = await promoter.promote(
        status=fake_status,
        served_name='op_smoke_cold_start',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(),
    )
    assert result.cold_start_expected_on_first_inference is True


@pytest.mark.asyncio
async def test_promote_warm_up_runs_batch_1_and_max_batch_after_the_load_and_clears_the_cold_flag(
    fake_status: TrainJobStatus,
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = FakeEngineControl().install(monkeypatch)
    promoter = _promoter(scratch_models_dir)
    result = await promoter.promote(
        status=fake_status,
        served_name='op_warm_up_ok',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(),
    )
    assert engine.load_calls == ['op_warm_up_ok']
    # batch 1 AND the config's max_batch_size, with blank uint8 pixels
    assert [(shape[0], dtype) for _n, shape, dtype in engine.infers] == [
        (1, 'uint8'),
        (8, 'uint8'),
    ]
    assert result.cold_start_expected_on_first_inference is False


@pytest.mark.asyncio
async def test_promote_warm_up_failure_keeps_the_cold_flag_and_does_not_fail_the_promote(
    fake_status: TrainJobStatus,
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeEngineControl(fail_infer=True).install(monkeypatch)
    promoter = _promoter(scratch_models_dir)
    result = await promoter.promote(
        status=fake_status,
        served_name='op_warm_up_bad',
        recorder=FakeRecorder(CLASS_MAP),
        native_converter=FakeConverter(),
        engine_builder=FakeEngines(),
    )
    assert result.frame_engine_loaded is True
    assert result.cold_start_expected_on_first_inference is True


@pytest.mark.asyncio
async def test_promote_without_overwrite_still_conflicts(
    fake_status: TrainJobStatus,
    scratch_models_dir: Path,
) -> None:
    """The 409 conflict guard must still fire for an existing *served*
    version when overwrite=False — versioning doesn't silently disable it."""
    model_dir = scratch_models_dir / 'op_smoke_v1'
    (model_dir / '1').mkdir(parents=True)
    (model_dir / '1' / 'model.onnx').write_bytes(b'x')

    promoter = _promoter(scratch_models_dir)
    with pytest.raises(ModelNameConflictError):
        await promoter.promote(
            status=fake_status,
            served_name='op_smoke_v1',
            recorder=FakeRecorder(CLASS_MAP),
            native_converter=FakeConverter(),
            engine_builder=FakeEngines(),
            overwrite=False,
        )


# =============================================================================
# the served head must be the NMS-free [300, 6] one
# =============================================================================


@pytest.mark.asyncio
async def test_promote_refuses_a_raw_one_to_many_head(
    fake_status: TrainJobStatus,
    fake_checkpoint: Path,
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curation.model_promote._helpers import write_float_image_onnx
    from src.services.training.promote_errors import PromoteError

    write_float_image_onnx(fake_checkpoint.with_suffix('.onnx'), out_dims=[84, 'anchors'])
    monkeypatch.setattr(ModelPromoter, '_trigger_load', AsyncMock(return_value=True))

    with pytest.raises(PromoteError, match=r'\[84, -1\]') as err:
        await _promoter(scratch_models_dir).promote(
            status=fake_status,
            served_name='raw_head_v1',
            recorder=FakeRecorder(CLASS_MAP),
            native_converter=FakeConverter(),
            engine_builder=FakeEngines(),
        )

    assert err.value.status_code == 422
    assert not (scratch_models_dir / 'raw_head_v1').exists()
