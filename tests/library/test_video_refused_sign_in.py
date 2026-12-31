"""The video analysis job when an engine refuses the server's sign-in: it ends at once as
``engine_credentials_refused``, backs off for nothing and marks nothing about the video."""

from __future__ import annotations

import contextlib
import uuid
from typing import TYPE_CHECKING, Any

import grpc
import pytest
from _video_analyse_fakes import (
    FakeCtx,
    FakeDb,
    FakeEngine,
    Script as Stream,
    World,
    end_event,
    still_event,
)
from clients._engine_door import SECRET, AsyncInterceptor, Door
from clients._video_engine_fake import Script, serving
from structlog.testing import capture_logs

from src.clients import frame_engine, video_engine
from src.clients.engine_control import EngineControlError
from src.config import engine_client
from src.config.video_engine import VideoEngineSettings
from src.core.exceptions import EngineUnavailableError
from src.domain.job_failure import JobFailedError
from src.services import engine_inference
from src.services.library.video import analyse_job, analyse_ports, analyse_run, analyse_stills
from src.services.models import residency
from src.services.periodic import video_dispatch


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


EVENTS = [still_event(0.0), end_event(1, 0.0, 90.0, done=True)]


@pytest.fixture
def secret_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / 'engine_client_secret'
    path.write_text(SECRET + '\n', encoding='utf-8')
    monkeypatch.setenv(engine_client.SECRET_FILE_VAR, str(path))
    return path


async def _refused_run(w: World) -> JobFailedError:
    with pytest.raises(JobFailedError) as failed:
        await analyse_job.analyse(FakeCtx(), w.ports(), priority='backlog')
    assert failed.value.code == 'engine_credentials_refused'
    assert w.sleeps == []
    assert (w.db.ledger, w.db.windows, w.follow_ups_made) == (None, 0, 0)
    return failed.value


@pytest.mark.asyncio
async def test_a_video_engine_that_refuses_the_secret_ends_the_job_at_once(
    socket_dir: Path, secret_file: Path
) -> None:
    door = Door(secret='another-secret-of-at-least-32-bytes')
    async with serving(Script(), socket_dir / 'v.sock', [AsyncInterceptor(door)]) as url:
        engine = video_engine.VideoEngineClient((url,))
        try:
            failed = await _refused_run(World(engine, FakeDb()))
        finally:
            await engine.close()
    assert str(failed) == engine_client.VIDEO_REFUSED_MESSAGE
    assert door.refused == ['Status']


@pytest.mark.asyncio
async def test_a_video_engine_that_refuses_only_the_analysis_ends_the_job_at_once(
    socket_dir: Path, secret_file: Path
) -> None:
    """A client that may read ``Status`` and may not analyse (its class or its folder is not allowed)."""
    script = Script(abort_after=0, abort_code=grpc.StatusCode.PERMISSION_DENIED)
    async with serving(script, socket_dir / 'v.sock') as url:
        engine = video_engine.VideoEngineClient((url,))
        try:
            await _refused_run(World(engine, FakeDb()))
        finally:
            await engine.close()
    assert len(script.requests) == 1


def _engine_refuses_the_call() -> EngineUnavailableError:
    """What :func:`engine_inference.run` raises for a frame engine that refused the call."""
    cause = frame_engine.EngineCallError('refused', overloaded=False, code='UNAUTHENTICATED')
    error = EngineUnavailableError('the image engine did not answer')
    error.__cause__ = cause
    return error


@pytest.mark.asyncio
async def test_a_photo_engine_that_refuses_a_still_stores_nothing_and_ends_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run(*_args: Any, **_kwargs: Any) -> None:
        raise _engine_refuses_the_call()

    monkeypatch.setattr(engine_inference, 'run', run)
    analyser = object.__new__(analyse_stills.StillAnalyser)
    for unused in ('_pool', '_plan'):  # read only to be passed to the refused call
        monkeypatch.setattr(analyser, unused, None, raising=False)
    w = World(FakeEngine([Stream(EVENTS) for _ in range(4)]), FakeDb())
    ports = w.ports()
    ports.analyse_still = analyser.analyse
    with pytest.raises(JobFailedError) as failed:
        await analyse_job.analyse(FakeCtx(), ports, priority='backlog')
    assert failed.value.code == 'engine_credentials_refused'
    assert (w.db.windows, w.db.frames, w.db.ledger, w.sleeps) == (0, {}, None, [])


@pytest.mark.asyncio
async def test_a_refused_model_load_for_a_video_is_not_backed_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def prepare(*_args: Any, **_kwargs: Any) -> None:
        raise EngineControlError('engine load pose: refused', status='StatusCode.UNAUTHENTICATED')

    monkeypatch.setattr(residency, 'prepare', prepare)
    with pytest.raises(JobFailedError) as failed:
        await analyse_ports.prepare_models(['pose'])
    assert failed.value.code == 'engine_credentials_refused'


@pytest.mark.asyncio
async def test_a_refused_read_at_the_start_of_the_job_fails_it_with_the_same_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield uuid.UUID(int=1)

    async def open_db(*_args: Any) -> None:
        raise EngineControlError('engine index: refused', status='StatusCode.UNAUTHENTICATED')

    async def pool(_ctx: Any) -> None:
        return None

    monkeypatch.delenv('OP_VIDEO_ANALYSE', raising=False)
    monkeypatch.setattr(analyse_run, 'bound_job_project', bound)
    monkeypatch.setattr(analyse_run, 'model_pool_for_job', pool)
    monkeypatch.setattr(analyse_run, 'job_model_pool', contextlib.nullcontext)
    monkeypatch.setattr(analyse_run, 'open_db', open_db)
    with pytest.raises(JobFailedError) as failed:
        await analyse_run.run_job(FakeCtx())
    assert failed.value.code == 'engine_credentials_refused'


@pytest.mark.asyncio
async def test_the_dispatch_tick_says_that_the_engine_refuses_it(
    monkeypatch: pytest.MonkeyPatch, socket_dir: Path, secret_file: Path
) -> None:
    @contextlib.asynccontextmanager
    async def held(_lock: Any) -> AsyncIterator[bool]:
        yield True

    async def publish(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(video_dispatch, 'tick_lock', held)
    monkeypatch.setattr(video_dispatch, 'publish_engines_ready', publish)
    door = Door(secret='another-secret-of-at-least-32-bytes')
    async with serving(Script(), socket_dir / 'v.sock', [AsyncInterceptor(door)]) as url:
        # A socket address is for tests; ``OP_VIDEO_ENGINE_URLS`` takes ``host:port`` only.
        settings = VideoEngineSettings('on', (url,))
        monkeypatch.setattr(VideoEngineSettings, 'from_env', lambda: settings)
        with capture_logs() as logs:
            assert await video_dispatch.tick() == {}
    [idle] = [e for e in logs if e['event'] == 'video_dispatch_idle']
    assert idle['reason'] == 'engine_credentials_refused'
