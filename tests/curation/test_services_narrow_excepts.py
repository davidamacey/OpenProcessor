"""The service and route layers catch the failures their callee documents and let any other one surface.

Each test pairs the documented failure (turned into a visible state, as before) with an unexpected one that
must reach the caller: a bug is not an empty answer, a default or a "not ready".
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from starlette.responses import Response

from src.app import factory, lifespan
from src.clients.task_queue import QueueUnavailableError
from src.routers import ocr
from src.routers.curation import _models_vlm, health
from src.services.config_store import open_vocab_validation
from src.services.curation import (
    open_vocab_ingest,
    ops_metrics_refresh,
    strategy_defaults,
    strategy_registry,
    vlm_strategies as vlm_strategies_module,
)
from src.services.curation.clustering import backend
from src.services.labeling.vlm_factory import VlmEndpointDeniedError


class _Upload:
    def __init__(self, error: Exception) -> None:
        self.filename = 'a.jpg'
        self._error = error

    async def read(self) -> bytes:
        raise self._error


def _db_error() -> OperationalError:
    return OperationalError('SELECT 1', {}, Exception('connection refused'))


# ---- the timing middleware -------------------------------------------------------------------


def _client_with_core_route(body: bytes) -> TestClient:
    application = factory.create_app()

    @application.get('/detect/probe-body')
    async def _probe() -> Response:
        return Response(content=body, media_type='application/json')

    return TestClient(application)


def test_a_core_body_that_is_not_json_is_sent_as_it_came() -> None:
    answer = _client_with_core_route(b'not json').get('/detect/probe-body')

    assert (answer.status_code, answer.content) == (200, b'not json')


def test_a_failure_that_is_not_a_parse_failure_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_data: Any, **_options: Any) -> bytes:
        raise RuntimeError('encoder bug')

    monkeypatch.setattr(factory, 'to_json', boom)

    with pytest.raises(RuntimeError, match='encoder bug'):
        _client_with_core_route(b'{"a": 1}').get('/detect/probe-body')


# ---- the event listener ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failing_event_listener_start_stops_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom() -> None:
        raise RuntimeError('listener config bug')

    monkeypatch.setattr('src.services.events.listener.start_listener', boom)

    with pytest.raises(RuntimeError, match='listener config bug'):
        await lifespan._start_event_listener()


# ---- reading an uploaded file ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_upload_that_cannot_be_read_is_a_failure_of_that_file() -> None:
    answer = await ocr.ocr_batch(images=cast('Any', [_Upload(OSError('spool read failed'))]))

    assert (answer.status, answer.failed_images) == ('all_failed', 1)
    assert answer.failures == [{'filename': 'a.jpg', 'index': 0, 'error': 'spool read failed'}]


@pytest.mark.asyncio
async def test_an_unexpected_read_failure_is_not_a_failure_of_the_file() -> None:
    with pytest.raises(RuntimeError, match='bug'):
        await ocr.ocr_batch(images=cast('Any', [_Upload(RuntimeError('bug'))]))


# ---- the VLM status probes -------------------------------------------------------------------


class _Endpoint:
    name = 'e'


@pytest.mark.asyncio
async def test_a_refused_endpoint_is_unavailable_on_the_status_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(_endpoint: Any) -> None:
        raise VlmEndpointDeniedError('host not allowed')

    monkeypatch.setattr('src.services.labeling.vlm_factory.assert_may_connect', refuse)

    assert await _models_vlm._live_health(cast('Any', _Endpoint())) == (
        'unavailable',
        'host not allowed',
    )


@pytest.mark.asyncio
async def test_an_unexpected_failure_of_the_status_probe_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def bug(_endpoint: Any) -> None:
        raise KeyError('bug')

    monkeypatch.setattr('src.services.labeling.vlm_factory.assert_may_connect', bug)

    with pytest.raises(KeyError):
        await _models_vlm._live_health(cast('Any', _Endpoint()))


@pytest.mark.asyncio
async def test_a_failed_vlm_state_refresh_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom() -> None:
        raise RuntimeError('no project bound')

    monkeypatch.setattr(_models_vlm, 'refresh_vlm_state', boom)
    monkeypatch.setattr(vlm_strategies_module, 'refresh_vlm_state', boom)

    with pytest.raises(RuntimeError, match='no project bound'):
        await _models_vlm.vlm_status_rows()
    with pytest.raises(RuntimeError, match='no project bound'):
        await vlm_strategies_module.vlm_strategies()


class _Store:
    async def ensure_fresh(self) -> None:
        return None


def _global_vlm_probe_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    async def refuse(_endpoint: Any) -> None:
        raise error

    monkeypatch.setattr('src.services.config_store.get_global_config_store', lambda: _Store())
    monkeypatch.setattr('src.services.labeling.vlm_endpoints.env_builtin', lambda: _Endpoint())
    monkeypatch.setattr('src.services.labeling.vlm_factory.assert_may_connect', refuse)


@pytest.mark.asyncio
async def test_a_refused_endpoint_is_configured_but_not_reachable_in_the_health_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _global_vlm_probe_with(monkeypatch, VlmEndpointDeniedError('host not allowed'))

    assert await health._probe_vlm(scoped=False) == {
        'reachable': False,
        'configured': True,
        'detail': 'host not allowed',
    }


@pytest.mark.asyncio
async def test_an_unexpected_failure_of_the_health_probe_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _global_vlm_probe_with(monkeypatch, KeyError('bug'))

    with pytest.raises(KeyError):
        await health._probe_vlm(scoped=False)


# ---- the segmenter probe ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_probe_that_raises_is_not_an_unreachable_segmenter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:4611')

    async def unavailable() -> tuple[str, str | None]:
        return 'unavailable', 'segmenter /health returned HTTP 503'

    async def bug() -> tuple[str, str | None]:
        raise KeyError('bug')

    issues = await open_vocab_validation._check_segmenter(True, unavailable)
    assert [i.message for i in issues] == ['segmenter /health returned HTTP 503']
    with pytest.raises(KeyError):
        await open_vocab_validation._check_segmenter(True, bug)


# ---- the GPU backend probes ------------------------------------------------------------------


def _cupy(error: Exception | None) -> SimpleNamespace:
    def device() -> int:
        if error is not None:
            raise error
        return 0

    runtime = SimpleNamespace(
        getDevice=device, getDeviceProperties=lambda _d: {'name': b'RTX A6000'}
    )
    return SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))


def test_a_cuda_runtime_failure_names_the_gpu_generically() -> None:
    assert backend._gpu_device_name(_cupy(RuntimeError('cudaErrorNoDevice'))) == (-1, 'GPU')
    assert backend._gpu_device_name(_cupy(None)) == (0, 'RTX A6000')


def test_an_unexpected_failure_reading_the_gpu_surfaces() -> None:
    with pytest.raises(KeyError):
        backend._gpu_device_name(_cupy(KeyError('bug')))


# ---- the open-vocabulary step after an ingest ------------------------------------------------


def _scheduling_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    async def active() -> tuple[str, int]:
        return 'set', 1

    async def mark(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def drain() -> bool:
        raise error

    monkeypatch.setattr(open_vocab_ingest, 'current_active_set', active)
    monkeypatch.setattr(open_vocab_ingest, 'open_vocab_origin', lambda *_a: object())
    monkeypatch.setattr(open_vocab_ingest, '_mark', mark)
    monkeypatch.setattr(open_vocab_ingest, 'start_drain', drain)


@pytest.mark.asyncio
@pytest.mark.parametrize('error', [QueueUnavailableError('broker down'), _db_error()])
async def test_an_infrastructure_failure_after_an_ingest_does_not_fail_it(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    _scheduling_with(monkeypatch, error)

    assert await open_vocab_ingest.schedule_open_vocab_after_ingest(['i'], stage_on=True) is False


@pytest.mark.asyncio
async def test_a_bug_in_the_step_after_an_ingest_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    _scheduling_with(monkeypatch, KeyError('bug'))

    with pytest.raises(KeyError):
        await open_vocab_ingest.schedule_open_vocab_after_ingest(['i'], stage_on=True)


# ---- the queue-depth gauges ------------------------------------------------------------------


def _totals_failing_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    @contextlib.asynccontextmanager
    async def tx(_session: Any, _what: str) -> Any:
        yield None

    async def totals(_session: Any, _ids: Any) -> Any:
        raise error

    monkeypatch.setattr(ops_metrics_refresh, 'deployment_tx', tx)
    monkeypatch.setattr(ops_metrics_refresh, 'project_totals', totals)


@pytest.mark.asyncio
async def test_an_unreadable_database_skips_the_queue_gauges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _totals_failing_with(monkeypatch, _db_error())
    logged: list[str] = []
    monkeypatch.setattr(
        ops_metrics_refresh.logger, 'warning', lambda event, **_kw: logged.append(event)
    )

    await ops_metrics_refresh.refresh_queues(cast('Any', None), [])

    assert logged == ['ops_metrics_queue_snapshot_failed']


@pytest.mark.asyncio
async def test_a_bug_reading_the_queue_totals_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    _totals_failing_with(monkeypatch, KeyError('bug'))

    with pytest.raises(KeyError):
        await ops_metrics_refresh.refresh_queues(cast('Any', None), [])


# ---- the methods list's settings read --------------------------------------------------------


def _settings_failing_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    async def settings(*, fresh: bool = False) -> dict[str, Any]:
        raise error

    monkeypatch.setattr('src.services.curation.settings_store.get_curation_settings', settings)


@pytest.mark.asyncio
async def test_an_unreadable_settings_store_answers_the_built_in_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings_failing_with(monkeypatch, _db_error())

    assert await strategy_registry._settings_doc_or_none() is None
    assert await strategy_defaults.resolve_effective_default(
        'sort'
    ) == strategy_defaults._hardcoded_default_for_axis('sort')


@pytest.mark.asyncio
async def test_a_bug_reading_the_settings_store_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    _settings_failing_with(monkeypatch, KeyError('bug'))

    with pytest.raises(KeyError):
        await strategy_registry._settings_doc_or_none()
    with pytest.raises(KeyError):
        await strategy_defaults.resolve_effective_default('sort')
