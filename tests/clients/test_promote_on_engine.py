"""A promoted model of a native family is converted, loaded, warmed, listed and unloaded through the frame
engine's repository API and tensor front, never Triton's HTTP API: a real gRPC engine
(``tests/clients/_engine_server.py``) holds each call to the engine's own rules."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import grpc
import httpx
import pytest
from clients._engine_server import TENSOR_MODELS, YOLO, Running
from curation.triton_promote._helpers import (
    CLASS_MAP,
    FakeEngineBuilder,
    FakeRecorder,
    write_float_image_onnx,
)

from src.config.model_repo import model_repo_dir
from src.services.training import model_registry, triton_reload
from src.services.training.job_models import TrainJobStatus
from src.services.training.promote_errors import (
    CheckpointNotFoundError,
    EngineBuildError,
    PromoteError,
    TritonLoadError,
)
from src.services.training.triton_promote import TritonPromoter


NAME = 'op_native_det'


@dataclass
class FakeConverter:
    """Stands in for the export image's ``weights.yolo convert``: writes the model folder."""

    fail: BaseException | None = None
    leave_nothing: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(self, checkpoint: Path, out_dir: Path, *, name: str, version: int) -> None:
        self.calls.append(
            {'checkpoint': checkpoint, 'out_dir': out_dir, 'name': name, 'version': version}
        )
        if self.fail is not None:
            raise self.fail
        if self.leave_nothing:
            return
        out_dir.mkdir(parents=True)
        (out_dir / 'model.safetensors').write_bytes(b'weights')
        (out_dir / 'model.json').write_text(
            json.dumps({'architecture': 'yolo26', 'name': name, 'version': version})
        )


@pytest.fixture
def repo(engine: Running, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The engine's repository directory, with the promoted name known to the engine and its tensor rules
    (a promoted detector serves like the shipped fused one)."""
    engine.engine.states[NAME] = ''
    monkeypatch.setitem(TENSOR_MODELS, NAME, {**TENSOR_MODELS[YOLO], 'name': NAME})

    def refuse(*_a: Any, **_k: Any) -> None:
        pytest.fail('Triton HTTP was called for a native model')

    monkeypatch.setattr(httpx, 'AsyncClient', refuse)
    return model_repo_dir()


@pytest.fixture
def status(tmp_path: Path) -> TrainJobStatus:
    run = tmp_path / 'jobs' / 'job-abc'
    run.mkdir(parents=True)
    (run / 'best.pt').write_bytes(b'checkpoint')
    write_float_image_onnx(run / 'best.onnx')
    return TrainJobStatus(
        job_id='job-abc',
        state='finished',
        checkpoint_path=str(run / 'best.pt'),
        eval={'map50': 0.9, 'per_class': []},
    )


def _promoter(repo: Path) -> TritonPromoter:
    return TritonPromoter(
        triton_models_dir=repo, triton_http_url='http://triton-must-not-be-called'
    )


async def _promote(
    repo: Path, status: TrainJobStatus, converter: FakeConverter | None, **kw: Any
) -> Any:
    return await _promoter(repo).promote(
        status=status,
        triton_name=NAME,
        recorder=kw.pop('recorder', FakeRecorder(CLASS_MAP)),
        engine_builder=FakeEngineBuilder(fail=AssertionError('the TensorRT builder ran')),
        native_converter=converter,
        max_batch_size=4,
        **kw,
    )


@pytest.mark.asyncio
async def test_a_native_promote_converts_places_loads_and_warms_on_the_engine(
    engine: Running, repo: Path, status: TrainJobStatus
) -> None:
    converter = FakeConverter()

    result = await _promote(repo, status, converter, overwrite=False)

    [call] = converter.calls
    assert (call['checkpoint'].name, call['name'], call['version']) == ('best.pt', NAME, 1)
    version_dir = repo / NAME / '1'
    assert sorted(p.name for p in version_dir.iterdir()) == ['model.json', 'model.safetensors']
    assert 'model.plan' not in {p.name for p in version_dir.iterdir()}
    assert (repo / NAME / 'config.pbtxt').is_file()
    assert (repo / NAME / 'labels.txt').read_text().split() == ['pickup', 'sedan']
    # loaded on the engine, and warmed at batch 1 and the max batch with blank uint8 pixels
    assert ('load', NAME) in engine.engine.calls
    assert engine.engine.states[NAME] == 'READY'
    assert [
        (r.model_name, list(r.inputs[0].shape), r.inputs[0].datatype) for r in engine.engine.infers
    ] == [
        (NAME, [1, 3, 640, 640], 'UINT8'),
        (NAME, [4, 3, 640, 640], 'UINT8'),
    ]
    assert result.triton_loaded is True
    assert result.cold_start_expected_on_first_inference is False
    # the resolver now names the engine for it
    from src.clients.model_server import ModelServer, server_for

    assert server_for(NAME) is ModelServer.ENGINE


@pytest.mark.asyncio
async def test_a_native_promote_without_a_converter_places_nothing(
    repo: Path, status: TrainJobStatus
) -> None:
    with pytest.raises(PromoteError, match='no converter'):
        await _promote(repo, status, None)
    assert not (repo / NAME).exists()


@pytest.mark.asyncio
async def test_a_conversion_that_leaves_no_model_places_nothing_and_records_nothing(
    repo: Path, status: TrainJobStatus
) -> None:
    recorder = FakeRecorder(CLASS_MAP)
    with pytest.raises(EngineBuildError, match=r'model\.json'):
        await _promote(repo, status, FakeConverter(leave_nothing=True), recorder=recorder)
    assert not (repo / NAME).exists()
    assert recorder.recorded == []


@pytest.mark.asyncio
async def test_a_failed_conversion_is_the_promotes_failure(
    repo: Path, status: TrainJobStatus
) -> None:
    with pytest.raises(EngineBuildError, match='does not verify'):
        await _promote(
            repo, status, FakeConverter(fail=EngineBuildError('conversion does not verify'))
        )
    assert not (repo / NAME).exists()


@pytest.mark.asyncio
async def test_a_promote_without_the_runs_checkpoint_is_refused(
    repo: Path, status: TrainJobStatus
) -> None:
    Path(status.checkpoint_path).unlink()  # type: ignore[arg-type]
    with pytest.raises(CheckpointNotFoundError):
        await _promote(repo, status, FakeConverter())
    assert not (repo / NAME).exists()


@pytest.mark.asyncio
async def test_an_engine_that_refuses_the_model_fails_the_promote_and_rolls_it_back(
    engine: Running, repo: Path, status: TrainJobStatus
) -> None:
    engine.engine.load_error[NAME] = (
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        'over budget: 9 GiB needed, 2 GiB free',
    )
    recorder = FakeRecorder(CLASS_MAP)

    with pytest.raises(TritonLoadError, match='over budget') as err:
        await _promote(repo, status, FakeConverter(), recorder=recorder)

    assert err.value.status_code == 502
    assert recorder.withdrawn == 1
    assert not (repo / NAME).exists()


@pytest.mark.asyncio
async def test_an_engine_that_cannot_be_reached_leaves_the_promote_done_but_not_loaded(
    engine: Running, repo: Path, status: TrainJobStatus
) -> None:
    engine.stop()

    result = await _promote(repo, status, FakeConverter())

    assert result.triton_loaded is False
    assert result.cold_start_expected_on_first_inference is True
    assert (repo / NAME / '1' / 'model.json').is_file()


@pytest.mark.asyncio
async def test_a_warm_up_the_engine_cannot_serve_is_a_cold_start_not_a_failed_promote(
    engine: Running, repo: Path, status: TrainJobStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(TENSOR_MODELS, NAME)  # the engine has no tensor entry for it

    result = await _promote(repo, status, FakeConverter())

    assert result.triton_loaded is True
    assert result.cold_start_expected_on_first_inference is True


@pytest.mark.asyncio
async def test_a_re_promote_over_a_loaded_model_unloads_it_first(
    engine: Running, repo: Path, status: TrainJobStatus
) -> None:
    await _promote(repo, status, FakeConverter())
    engine.engine.calls.clear()

    result = await _promote(repo, status, FakeConverter(), overwrite=True)

    assert result.version == '2'
    assert [c[0] for c in engine.engine.calls if c[0] in ('unload', 'load')] == ['unload', 'load']
    assert engine.engine.states[NAME] == 'READY'


@pytest.mark.asyncio
async def test_unloading_a_native_promoted_model_goes_to_the_engine_and_removes_its_files(
    engine: Running, repo: Path, status: TrainJobStatus
) -> None:
    await _promote(repo, status, FakeConverter())

    result = await _promoter(repo).unload(NAME)

    assert result.triton_unloaded
    assert result.directory_removed
    assert ('unload', NAME) in engine.engine.calls
    assert not (repo / NAME).exists()


@pytest.mark.asyncio
async def test_an_engine_that_does_not_confirm_the_unload_keeps_the_files(
    engine: Running, repo: Path, status: TrainJobStatus
) -> None:
    await _promote(repo, status, FakeConverter())
    engine.stop()

    with pytest.raises(PromoteError, match='did not confirm unload'):
        await _promoter(repo).unload(NAME)
    assert (repo / NAME / '1' / 'model.json').is_file()


@pytest.mark.asyncio
async def test_the_periodic_reload_asks_the_engine_for_a_native_model_and_loads_it_there(
    engine: Running, repo: Path, status: TrainJobStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _promote(repo, status, FakeConverter())
    engine.engine.states[NAME] = 'UNAVAILABLE'  # lost by an engine restart

    async def live() -> list[Any]:
        from types import SimpleNamespace

        return [SimpleNamespace(promotion=SimpleNamespace(triton_model_name=NAME))]

    monkeypatch.setattr(model_registry, 'all_live', live)

    first = await triton_reload.reload_promoted_models(_promoter(repo))
    second = await triton_reload.reload_promoted_models(_promoter(repo))

    assert first == {'status': 'ok', 'reloaded': [NAME], 'failed': []}
    assert second == {'status': 'ok', 'reloaded': [], 'failed': []}  # READY now: left alone


@pytest.mark.asyncio
async def test_the_reload_reports_an_engine_that_cannot_be_asked(
    engine: Running, repo: Path, status: TrainJobStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _promote(repo, status, FakeConverter())
    engine.stop()

    async def live() -> list[Any]:
        from types import SimpleNamespace

        return [SimpleNamespace(promotion=SimpleNamespace(triton_model_name=NAME))]

    monkeypatch.setattr(model_registry, 'all_live', live)

    result = await triton_reload.reload_promoted_models(_promoter(repo))

    assert result['status'] == 'error'
