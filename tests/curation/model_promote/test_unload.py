"""unload(): directory removal, refusal on a failed unload, the engine call used."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from curation.model_promote._helpers import FakeEngineControl, _make_promoted_model_dir, _promoter
from src.services.training.model_promote import ModelPromoter, UnloadResult
from src.services.training.promote_errors import ModelNotPromotedError, ModelUnloadError


if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# unload() — follow-up gap 2 (Appendix D item 3, 2026-09-11)
#
# Mirrors promote()'s test style: a disposable tmp_path stands in for the
# model repo, and _trigger_unload is mocked so no engine call ever happens. Never touches the real models/ directory.
# =============================================================================


@pytest.mark.asyncio
async def test_unload_happy_path_unloads_and_removes_directory(
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The happy path: the frame engine confirms unload (mocked — no real HTTP call),
    then the model repo directory is actually removed from disk."""
    name = 'op_smoke_unload_v1'
    model_dir = _make_promoted_model_dir(scratch_models_dir, name)
    assert model_dir.is_dir()

    trigger = AsyncMock(return_value=True)
    monkeypatch.setattr(ModelPromoter, '_trigger_unload', trigger)

    promoter = _promoter(scratch_models_dir)
    result: UnloadResult = await promoter.unload(name)

    trigger.assert_awaited_once_with(name)
    assert result.served_name == name
    assert result.frame_engine_unloaded is True
    assert result.directory_removed is True
    assert not model_dir.exists(), 'model repo directory must be gone after a successful unload'


@pytest.mark.asyncio
async def test_unload_missing_model_dir_raises_not_promoted(scratch_models_dir: Path) -> None:
    promoter = _promoter(scratch_models_dir)
    with pytest.raises(ModelNotPromotedError):
        await promoter.unload('never_promoted_model')


@pytest.mark.asyncio
async def test_unload_refuses_to_delete_when_the_engine_unload_fails(
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before this method existed there was no code path at all; the
    invariant that matters going forward is that a failed/unreachable
    model unload must NEVER be followed by an rmtree — deleting files out
    from under a model the frame engine still thinks is loaded is exactly the kind
    of irreversible mistake P1-10 already burned once (promote's old
    rmtree-before-copy bug)."""
    name = 'op_smoke_unload_v1'
    model_dir = _make_promoted_model_dir(scratch_models_dir, name)

    monkeypatch.setattr(ModelPromoter, '_trigger_unload', AsyncMock(return_value=False))

    promoter = _promoter(scratch_models_dir)
    with pytest.raises(ModelUnloadError):
        await promoter.unload(name)

    assert model_dir.is_dir(), 'directory must survive a failed/unconfirmed model unload'
    assert (model_dir / '1' / 'model.onnx').read_bytes() == b'THROWAWAY-SMOKE-WEIGHTS'


@pytest.mark.asyncio
async def test_unload_asks_the_engine_to_unload_not_load(
    scratch_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real (unmocked) _trigger_unload makes the engine's unload call, never a load: a
    copy-paste from _trigger_load would silently re-load the model instead of releasing it."""
    name = 'op_smoke_unload_v1'
    _make_promoted_model_dir(scratch_models_dir, name)
    engine = FakeEngineControl(ready={name}).install(monkeypatch)

    await _promoter(scratch_models_dir).unload(name)

    assert engine.unload_calls == [name]
    assert engine.load_calls == []
