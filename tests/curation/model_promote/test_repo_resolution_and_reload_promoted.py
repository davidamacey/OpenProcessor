"""Model repo resolution at construction time, and reload_promoted_models."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from curation.model_promote._helpers import FakeEngineControl, _make_promoted_model_dir, _promoter
from src.config.model_repo import DEFAULT_MODEL_REPO, model_repo_dir
from src.services.training.model_promote import ModelPromoter
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# OP_MODEL_REPO resolved at construction
# time, not baked in as an import-time constant. A deployment overlay that
# mounts the model repo somewhere other than /app/models (the
# private deployment mounts it at /models) previously had promote() write
# into a directory frame engine never reads, with no error at all -- the write
# "succeeds" against the container's own writable layer.
# =============================================================================


def test_default_promoter_uses_app_models_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MODEL_REPO', raising=False)

    promoter = ModelPromoter()

    assert promoter.engine_models_dir == DEFAULT_MODEL_REPO


def test_promoter_honors_op_model_repo_env_at_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """This is the exact bug: a deployment sets OP_MODEL_REPO=/models
    (matching where the repo is actually mounted), but a promoter built
    with no explicit `engine_models_dir` used to always resolve to the
    hard-coded /app/models constant, regardless of the env var."""
    override = tmp_path / 'models'
    monkeypatch.setenv('OP_MODEL_REPO', str(override))

    promoter = ModelPromoter()

    assert promoter.engine_models_dir == override
    assert promoter.engine_models_dir != DEFAULT_MODEL_REPO


def test_explicit_constructor_args_still_win_over_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_MODEL_REPO', '/should-not-be-used')
    explicit = tmp_path / 'explicit'

    promoter = ModelPromoter(engine_models_dir=explicit)

    assert promoter.engine_models_dir == explicit


def test_model_repo_dir_matches_promoter_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_MODEL_REPO', raising=False)
    assert model_repo_dir() == DEFAULT_MODEL_REPO


# =============================================================================
# reload_promoted_models
# =============================================================================


@pytest.mark.asyncio
async def test_reload_promoted_models_skips_already_ready_models(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.training.model_reload import reload_promoted_models

    _make_promoted_model_dir(scratch_models_dir, 'op_ready_v1')
    engine = FakeEngineControl(ready={'op_ready_v1'}).install(monkeypatch)

    result = await reload_promoted_models(_promoter(scratch_models_dir))

    assert result == {'status': 'ok', 'reloaded': [], 'failed': []}
    assert engine.load_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize('honor_unloaded', [True, False])
async def test_reload_promoted_models_leaves_a_model_that_is_turned_off(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch, honor_unloaded: bool
) -> None:
    from src.services.training.model_reload import reload_promoted_models

    serve_models_off(monkeypatch, 'op_off_v1')
    _make_promoted_model_dir(scratch_models_dir, 'op_off_v1')
    engine = FakeEngineControl().install(monkeypatch)
    engine.known.add('op_off_v1')

    result = await reload_promoted_models(
        _promoter(scratch_models_dir), honor_unloaded=honor_unloaded
    )

    assert result == {'status': 'ok', 'reloaded': [], 'failed': []}
    assert engine.load_calls == []


@pytest.mark.asyncio
async def test_reload_promoted_models_reloads_unavailable_promoted_models(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.training.model_reload import reload_promoted_models

    _make_promoted_model_dir(scratch_models_dir, 'op_stranded_v1')
    engine = FakeEngineControl().install(monkeypatch)
    engine.known.add('op_stranded_v1')

    result = await reload_promoted_models(_promoter(scratch_models_dir))

    assert result == {'status': 'ok', 'reloaded': ['op_stranded_v1'], 'failed': []}
    assert engine.load_calls == ['op_stranded_v1']


@pytest.mark.asyncio
@pytest.mark.parametrize('honor_unloaded', [True, False])
async def test_reload_promoted_models_leaves_a_promotion_that_is_still_being_built(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch, honor_unloaded: bool
) -> None:
    """The row is live and the folder is placed minutes before the engines are built."""
    import _fake_model_registry

    from src.services.training.model_reload import reload_promoted_models

    _make_promoted_model_dir(scratch_models_dir, 'op_building_v1')
    _make_promoted_model_dir(scratch_models_dir, 'op_stranded_v1')
    registry = _fake_model_registry.current()
    assert registry is not None
    registry.building.add('op_building_v1')
    engine = FakeEngineControl().install(monkeypatch)

    result = await reload_promoted_models(
        _promoter(scratch_models_dir), honor_unloaded=honor_unloaded
    )

    assert result == {'status': 'ok', 'reloaded': ['op_stranded_v1'], 'failed': []}
    assert engine.load_calls == ['op_stranded_v1']


@pytest.mark.asyncio
async def test_reload_promoted_models_ignores_non_promoted_model_dirs(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model dir with no live promotion (e.g. a core pipeline model) is
    never a reload target, ready or not."""
    from src.services.training.model_reload import reload_promoted_models

    core_dir = scratch_models_dir / 'core_model'
    (core_dir / '1').mkdir(parents=True)
    (core_dir / 'config.pbtxt').write_text('# core, no promotion')
    engine = FakeEngineControl().install(monkeypatch)
    engine.known.add('core_model')

    result = await reload_promoted_models(_promoter(scratch_models_dir))

    assert result == {'status': 'ok', 'reloaded': [], 'failed': []}
    assert engine.load_calls == []


@pytest.mark.asyncio
async def test_reload_promoted_models_is_best_effort_on_an_unreachable_engine(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.clients.engine_control import EngineControlError
    from src.services.training.model_reload import reload_promoted_models

    _make_promoted_model_dir(scratch_models_dir, 'op_v1')
    engine = FakeEngineControl().install(monkeypatch)

    async def down() -> list[dict[str, str]]:
        raise EngineControlError('unreachable', status='OSError')

    monkeypatch.setattr(engine, 'index', down)

    result = await reload_promoted_models(_promoter(scratch_models_dir))

    assert result['status'] == 'error'
    assert result['reloaded'] == []


@pytest.mark.asyncio
async def test_unloaded_model_is_never_resurrected_by_reload_promoted_models(
    scratch_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unload must remove the model from reload_promoted_models' record, not just from the
    engine's live index -- otherwise the next reconcile tick (or an engine restart) would silently
    reload something an operator deliberately unloaded. unload() rmtree's the whole model dir,
    which is exactly what ends its live promotion for the discovery scan below."""
    from src.services.training.model_reload import reload_promoted_models

    name = 'op_deliberately_unloaded_v1'
    model_dir = _make_promoted_model_dir(scratch_models_dir, name)
    promoter = _promoter(scratch_models_dir)

    monkeypatch.setattr(ModelPromoter, '_trigger_unload', AsyncMock(return_value=True))
    await promoter.unload(name)
    assert not model_dir.exists()

    # Even if the engine still (implausibly) lists it UNAVAILABLE, there is no live promotion
    # left to discover -- no load call.
    engine = FakeEngineControl().install(monkeypatch)
    engine.known.add(name)

    result = await reload_promoted_models(promoter)

    assert result == {'status': 'ok', 'reloaded': [], 'failed': []}
    assert engine.load_calls == []
