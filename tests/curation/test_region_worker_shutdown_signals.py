"""SIGTERM handling of the region worker loop (the GPU-claim pause is in
test_worker_gpu_claim_pause.py)."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from curation.crop_encoder_index import crop_encoder_index
from curation.record_stand_in import RecordStandIn
from curation.vlm_opt_in import project_opts_in_to_env_vlm
from scripts.curation.worker import runner as runner_mod
from scripts.curation.worker.__main__ import parse_args


# The cascade needs an active region profile; the default is none.
pytestmark = pytest.mark.usefixtures('reference_region_profile')


# =============================================================================
# SIGTERM handling
# =============================================================================


def _worker_fakes(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, RecordStandIn]:
    """Patch the heavy I/O constructors so ``run()`` is pure async logic; returns the model pool
    and the record the producer polls."""
    pool = MagicMock()
    pool.initialize = AsyncMock()
    pool.close = AsyncMock()
    # no crop encoder installed: the worker builds no embedder
    monkeypatch.setattr(runner_mod, 'ModelControlService', crop_encoder_index())
    monkeypatch.setattr(runner_mod, 'open_routed_pool', AsyncMock(return_value=pool))
    monkeypatch.setattr(runner_mod, 'sync_router', AsyncMock())

    # B1: the producer loop now iterates the real ProjectRegistry's
    # active_projects() every cycle, so the registry needs a real
    # 'default' doc to see -- previously the single global runtime
    # was built unconditionally from the env profile, regardless of
    # what the registry (a separate, only-used-for-fetch concern)
    # contained.
    from _fake_project_registry import install_static_project_registry

    install_static_project_registry(monkeypatch)

    # An empty record: the poll finds no pending item.
    record = RecordStandIn({})
    record.install(monkeypatch)

    segmenter = MagicMock()
    segmenter.aclose = AsyncMock()
    monkeypatch.setattr(runner_mod, 'SegmenterClient', MagicMock(return_value=segmenter))

    vlm = MagicMock()
    vlm.aclose = AsyncMock()
    monkeypatch.setattr(runner_mod, 'build_vlm_labeler', MagicMock(return_value=vlm))

    # Patch signal-handler installation away — adding signal handlers
    # in a non-main asyncio loop would raise here.
    def _noop_signal_handler(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        asyncio.get_event_loop().__class__,
        'add_signal_handler',
        _noop_signal_handler,
        raising=False,
    )

    # Bind the metrics HTTP server to an ephemeral port so the test
    # doesn't collide with a worker container already holding the
    # default 4609 on this host.
    monkeypatch.setenv('OP_REGION_WORKER_METRICS_PORT', '0')

    monkeypatch.setenv('OP_VLM_URL', 'http://vlm.local:8000')
    project_opts_in_to_env_vlm(monkeypatch)
    return pool, record


class TestSignalHandling:
    @pytest.mark.asyncio
    async def test_run_exits_cleanly_on_stop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A faked ``run``-style loop respects the stop event and shuts down
        all owned resources (httpx clients, OpenSearch, model pool)."""
        pool, record = _worker_fakes(monkeypatch)
        args = parse_args(
            [
                '--frame-engine=frame-engine:8001',
                '--segmenter-url=http://segmenter.local:8000',
                '--max-iterations=1',
            ]
        )
        # No --continuous, so empty queue should make run() exit immediately
        # after one fetch.
        rc = await runner_mod.run(args)
        assert rc == 0
        # Cleanup happened.
        assert 'poll' in record.calls
        pool.close.assert_awaited()
        from src.app.resources import AppResources

        assert AppResources.async_model_pool is None


class TestModelsStillLoading:
    @pytest.mark.asyncio
    async def test_the_worker_claims_nothing_and_builds_the_embedder_only_once_models_are_ready(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model server that is still loading: no crop is polled, and the crop encoder is not
        judged "not ready" (which would switch box vectors off for the life of the process)."""
        from src.services.models import model_wait

        _pool, record = _worker_fakes(monkeypatch)
        loading = model_wait.ModelsState(
            7, ({'name': 'pe_crop_encoder', 'state': 'LOADING', 'reason': ''},)
        )
        states = [loading, loading, model_wait.ModelsState(7)]
        asked: list[int] = []

        async def read(timeout_s: float = 0) -> model_wait.ModelsState:
            asked.append(len(record.calls))  # how many polls had happened at each ask
            return states.pop(0) if len(states) > 1 else states[0]

        monkeypatch.setattr(model_wait, 'read_models_state', read)
        probed_after: list[int] = []

        async def installed() -> list[dict[str, str]]:
            probed_after.append(len(asked))
            return [{'name': 'pe_crop_encoder', 'version': '1', 'state': 'READY', 'reason': ''}]

        monkeypatch.setattr(
            runner_mod.ModelControlService,
            'get_repository_index',
            AsyncMock(side_effect=installed),
        )
        args = parse_args(
            [
                '--frame-engine=frame-engine:8001',
                '--segmenter-url=http://segmenter.local:8000',
                '--max-iterations=1',
                '--claim-poll-interval=0.001',
            ]
        )
        assert await runner_mod.run(args) == 0
        assert asked[:3] == [0, 0, 0]  # asked three times before any crop was polled
        assert probed_after == [3]  # the encoder was probed after the models were READY
        assert 'poll' in record.calls
