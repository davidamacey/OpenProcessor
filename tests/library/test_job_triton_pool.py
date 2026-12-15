"""A worker that holds only a frame-engine pool still reaches Triton when models load on demand.

``engine_inference`` asks ``AppResources.async_triton_pool`` to load a plan's models and to load one again after the
idle unload took it (``OP_MODEL_ON_DEMAND``). The video analysis and the text re-read run in a worker with no app
lifespan, so each opens a pool of its own for the job (the client factory ``TRITON_CLIENT``), points ``AppResources``
at it for the body of the job and puts the previous value back after. The pool is opened whatever the switch says:
the models of the inactive embedding family load on demand on every install.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.app.resources import AppResources, get_async_triton_pool, job_triton_pool
from src.services.library.video import analyse_run
from src.services.models import job_pool
from src.services.models.job_pool import TRITON_CLIENT
from src.tasks import region_text
from tests._fake_args import fake_job_context


class _Pool:
    """Stands for the job's own pool on the Triton server."""


class _Ctx:
    """The part of ``JobContext`` the job body reaches: ``client`` builds a client on first use."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.pool = _Pool()
        self.params: dict[str, Any] = {}

    async def client(self, name: str) -> Any:
        self.asked.append(name)
        return self.pool


@pytest.fixture(autouse=True)
def _no_app_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AppResources, 'async_triton_pool', None)


@pytest.mark.asyncio
async def test_with_on_demand_the_job_asks_for_its_triton_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    ctx = _Ctx()

    pool = await job_pool.triton_pool_for_job(fake_job_context(ctx))

    assert cast('Any', pool) is ctx.pool
    assert ctx.asked == [TRITON]


TRITON = TRITON_CLIENT


@pytest.mark.asyncio
async def test_without_on_demand_the_job_still_asks_for_its_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library may use the embedding family that is not preloaded, and its models load on demand."""
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'false')
    ctx = _Ctx()

    pool = await job_pool.triton_pool_for_job(fake_job_context(ctx))

    assert cast('Any', pool) is ctx.pool
    assert ctx.asked == [TRITON]


def test_the_pool_is_the_apps_for_the_body_and_the_old_value_comes_back() -> None:
    pool = _Pool()
    with job_triton_pool(cast('Any', pool)):
        assert cast('Any', get_async_triton_pool()) is pool
    assert AppResources.async_triton_pool is None


def test_the_old_value_comes_back_when_the_body_raises() -> None:
    with pytest.raises(RuntimeError, match='body failed'), job_triton_pool(cast('Any', _Pool())):
        raise RuntimeError('body failed')
    assert AppResources.async_triton_pool is None


def test_no_pool_leaves_the_apps_pool_alone() -> None:
    app_pool = _Pool()
    AppResources.async_triton_pool = cast('Any', app_pool)
    with job_triton_pool(None):
        assert cast('Any', AppResources.async_triton_pool) is app_pool
    assert cast('Any', AppResources.async_triton_pool) is app_pool


@pytest.mark.asyncio
async def test_the_video_job_runs_its_analysis_with_the_job_pool_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A still's engine call, inside ``analyse``, finds a Triton pool to load a model with and retry."""
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'on')
    ctx = _Ctx()
    seen: list[Any] = []

    class _Bound:
        async def __aenter__(self) -> str:
            return 'project'

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def open_boxes(*_a: Any, **_k: Any) -> None:
        return None

    async def open_db(*_a: Any, **_k: Any) -> tuple[object, Any]:
        return SimpleNamespace(open_boxes=open_boxes), SimpleNamespace(trashed=False)

    async def resolve_run(*_a: Any, **_k: Any) -> object:
        return SimpleNamespace(choice=SimpleNamespace(runs=lambda _stage: False))

    def open_ports(*_a: Any, **_k: Any) -> object:
        return object()

    async def analyse(*_a: Any, **_k: Any) -> str:
        seen.append(get_async_triton_pool())
        return 'done'

    monkeypatch.setattr(analyse_run, 'bound_job_project', lambda _ctx: _Bound())
    monkeypatch.setattr(analyse_run, 'open_db', open_db)
    monkeypatch.setattr(analyse_run, 'resolve_run', resolve_run)
    monkeypatch.setattr(analyse_run, 'open_ports', open_ports)
    monkeypatch.setattr(analyse_run, 'analyse', analyse)

    result: Any = await analyse_run.run_job(fake_job_context(ctx))

    assert result == 'done'
    assert seen == [ctx.pool]
    assert AppResources.async_triton_pool is None


@pytest.mark.asyncio
async def test_the_video_job_asks_for_the_triton_pool_without_on_demand_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'false')
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'on')
    ctx = _Ctx()

    class _Bound:
        async def __aenter__(self) -> str:
            return 'project'

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def open_db(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(analyse_run, 'bound_job_project', lambda _ctx: _Bound())
    monkeypatch.setattr(analyse_run, 'open_db', open_db)

    await analyse_run.run_job(fake_job_context(ctx))

    assert TRITON in ctx.asked


@pytest.mark.asyncio
async def test_the_factory_opens_a_pool_that_follows_the_serving_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[dict[str, Any]] = []

    async def open_routed_pool(**kwargs: Any) -> _Pool:
        opened.append(kwargs)
        return _Pool()

    monkeypatch.setattr(job_pool, 'open_routed_pool', open_routed_pool)

    assert isinstance(await job_pool.open_triton_pool(), _Pool)
    assert opened == [{'pool_size': 2, 'max_concurrent': 8}]


@pytest.mark.asyncio
async def test_a_choice_with_pose_gives_the_ports_and_the_boxes_the_pose_model_of_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'on')
    spec = SimpleNamespace(model='pose_model')
    given: dict[str, Any] = {}

    class _Bound:
        async def __aenter__(self) -> str:
            return 'project'

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def open_boxes(plan: Any, pose: Any) -> None:
        given['boxes'] = pose

    async def open_db(*_a: Any, **_k: Any) -> tuple[object, Any]:
        return SimpleNamespace(open_boxes=open_boxes), SimpleNamespace(trashed=False)

    async def resolve_run(*_a: Any, **_k: Any) -> object:
        return SimpleNamespace(choice=SimpleNamespace(runs=lambda stage: stage == 'pose'))

    async def pose_spec() -> Any:
        return spec

    def open_ports(*args: Any, **_k: Any) -> object:
        given['ports'] = args[-1]
        return object()

    async def analyse(*_a: Any, **_k: Any) -> str:
        return 'done'

    monkeypatch.setattr(analyse_run, 'bound_job_project', lambda _ctx: _Bound())
    monkeypatch.setattr(analyse_run, 'open_db', open_db)
    monkeypatch.setattr(analyse_run, 'resolve_run', resolve_run)
    monkeypatch.setattr(analyse_run, 'open_ports', open_ports)
    monkeypatch.setattr(analyse_run, 'analyse', analyse)
    monkeypatch.setattr(analyse_run.engine_inference, 'pose_spec', pose_spec)

    await analyse_run.run_job(fake_job_context(_Ctx()))

    assert given == {'boxes': spec, 'ports': spec}


def test_both_workers_register_the_triton_client() -> None:
    from src.tasks import library_video_analyse

    assert TRITON in library_video_analyse.CLIENT_FACTORIES
    assert region_text.TRITON_CLIENT is TRITON_CLIENT
