"""``region_fp_centroids``: the start queues one row on the jobs queue (409 while active) and the
handler builds the centroids, then pulls tight matches only when asked."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest
from fixtures.job_rows import make_project, sql

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.domain.job_failure import JobFailedError
from src.services.clustering import region_fp_job
from src.services.clustering.run import RunRefusedError
from src.services.jobs.service import start_job
from tests._fake_args import fake_job_context


KIND = 'region_fp_centroids'


async def _start(project: Any) -> Any:
    async with async_session_factory()() as session:
        return await start_job(
            session, KIND, project, params={'auto_fp_threshold': 0.0}, requested_by='test'
        )


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_start_queues_one_row_on_the_jobs_queue(pg, job_env, producer, wakes) -> None:
    project = make_project(pg)
    result = await _start(project)
    [(status, queue, kind)] = sql(
        pg, 'SELECT status, queue, kind FROM jobs WHERE id = %s', result.job.id
    )
    assert (status, queue, kind) == ('queued', 'jobs', KIND)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_second_start_while_one_is_active_is_job_busy(pg, job_env, producer, wakes) -> None:
    project = make_project(pg)
    await _start(project)
    with pytest.raises(RequestRejectedError) as busy:
        await _start(project)
    assert (busy.value.status_code, busy.value.detail['error']) == (409, 'job_busy')


PROJECT = uuid.UUID(int=4)


class _Ctx:
    def __init__(
        self,
        threshold: float,
        *,
        slug: str | None = 'p',
        project_id: uuid.UUID | None = PROJECT,
    ) -> None:
        self.params = {'auto_fp_threshold': threshold}
        self.project_slug = slug
        self.project_id = project_id

    @contextlib.asynccontextmanager
    async def session(self) -> Any:
        yield 'session'

    async def progress(self, *_a: Any) -> None:
        return None

    def cancelled(self) -> bool:
        return False


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def build(session: Any, project_id: Any) -> dict[str, Any]:
        assert (session, project_id) == ('session', PROJECT)
        seen.append('build')
        return {'status': 'success'}

    async def auto(open_session: Any, project_id: Any, *, threshold: float) -> dict[str, Any]:
        assert project_id == PROJECT
        seen.append(f'auto:{threshold}')
        return {'status': 'success', 'n_boxes_moved': 3}

    async def resolve(_slug: str) -> object:
        return object()

    monkeypatch.setattr(region_fp_job, 'build_region_fp_centroids', build)
    monkeypatch.setattr(region_fp_job, 'auto_assign_fp_from_centroids', auto)
    monkeypatch.setattr(region_fp_job, 'resolve_project', resolve)
    monkeypatch.setattr(region_fp_job, 'bind_project', lambda _record: contextlib.nullcontext())
    return seen


@pytest.mark.asyncio
async def test_threshold_zero_builds_only(calls: list[str]) -> None:
    result = await region_fp_job.region_fp_centroids(fake_job_context(_Ctx(0.0)))
    assert calls == ['build']
    assert 'auto_fp' not in result


@pytest.mark.asyncio
async def test_a_threshold_pulls_matches_after_the_build(calls: list[str]) -> None:
    result = await region_fp_job.region_fp_centroids(fake_job_context(_Ctx(0.2)))
    assert calls == ['build', 'auto:0.2']
    assert result['auto_fp']['n_boxes_moved'] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'ctx',
    [_Ctx(0.0, slug=None), _Ctx(0.0, project_id=None)],
    ids=['no slug', 'no project id'],
)
async def test_a_job_with_no_project_fails_as_run_refused(calls: list[str], ctx: _Ctx) -> None:
    with pytest.raises(JobFailedError) as failed:
        await region_fp_job.region_fp_centroids(fake_job_context(ctx))

    assert failed.value.code == 'run_refused'
    assert 'needs a project' in str(failed.value)
    assert calls == []


@pytest.mark.asyncio
async def test_a_refusal_of_the_build_fails_the_job_as_run_refused(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(_session: Any, _project: Any) -> dict[str, Any]:
        raise RunRefusedError('the project has no primary box embedding space')

    monkeypatch.setattr(region_fp_job, 'build_region_fp_centroids', refuse)

    with pytest.raises(JobFailedError) as failed:
        await region_fp_job.region_fp_centroids(fake_job_context(_Ctx(0.2)))

    assert failed.value.code == 'run_refused'
    assert calls == []


def test_the_handler_is_wrapped_as_cluster_run_is() -> None:
    import inspect

    source = inspect.getsource(region_fp_job.region_fp_centroids)
    assert 'try:' in source
    assert 'except RunRefusedError' in source
    assert 'opensearch' not in inspect.getsource(region_fp_job)
