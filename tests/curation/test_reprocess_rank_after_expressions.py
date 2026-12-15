"""A reprocess that gave a library the ``expressions`` stage ranks its stacks again (plan 17 section 3.5).

The stored tops were chosen before the smile and eyes counts existed; the library's own rank job
(``library_stack_rank``) puts them right. It is started once when the job finishes, with the job's id as its
idempotency key, so a redelivered finish starts nothing twice; a pass already running is left to run.
"""

from __future__ import annotations

from typing import Any

import pytest
from jobs_fakes import FakeJobContext

from src.core.exceptions import RequestRejectedError
from src.services.curation import reprocess_job
from src.services.curation.ingest import CurationIngestService
from tests._fake_args import fake_as


class _Started:
    def __init__(self, busy: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.busy = busy

    async def __call__(self, session: Any, kind: str, project: Any, **kw: Any) -> Any:
        self.calls.append({'kind': kind, 'project': project, **kw})
        if self.busy:
            raise RequestRejectedError(409, {'error': 'job_busy', 'message': 'busy'})


class _Factory:
    def __call__(self) -> Any:
        return self

    def __aenter__(self) -> Any:
        return self._enter()

    async def _enter(self) -> object:
        return object()

    async def __aexit__(self, *_a: object) -> None:
        return None


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> _Started:
    recorder = _Started()
    monkeypatch.setattr(reprocess_job, 'start_job', recorder)
    monkeypatch.setattr(reprocess_job, 'async_session_factory', lambda: _Factory())
    return recorder


def _ctx(scopes: list[str]) -> FakeJobContext:
    return FakeJobContext({'scopes': scopes, 'images_total': 0, 'embed': None})


async def _run(ctx: FakeJobContext) -> None:
    await reprocess_job.run_reprocess(ctx, fake_as(CurationIngestService, None))


@pytest.mark.asyncio
async def test_a_finished_expressions_reprocess_starts_the_rank_job_once(started: _Started) -> None:
    ctx = _ctx(['expressions'])
    await _run(ctx)
    [call] = started.calls
    assert call['kind'] == 'library_stack_rank'
    assert call['project'] == ctx.project_id
    assert call['parent_job_id'] == ctx.job_id
    assert call['idempotency_key'] == f'library_stack_rank:after_expressions:{ctx.job_id}'


@pytest.mark.asyncio
async def test_a_reprocess_of_other_scopes_starts_no_rank_job(started: _Started) -> None:
    await _run(_ctx(['focus', 'embed']))
    assert started.calls == []


@pytest.mark.asyncio
async def test_a_cancelled_expressions_reprocess_starts_no_rank_job(started: _Started) -> None:
    ctx = FakeJobContext({'scopes': ['expressions'], 'images_total': 1, 'embed': None})
    ctx.cancel_now()
    await _run(ctx)
    assert started.calls == []


@pytest.mark.asyncio
async def test_a_rank_pass_already_running_is_left_to_run(started: _Started) -> None:
    started.busy = True
    await _run(_ctx(['expressions']))
    assert len(started.calls) == 1


@pytest.mark.asyncio
async def test_any_other_refusal_is_raised(
    started: _Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> Any:
        raise RequestRejectedError(409, {'error': 'project_tiers_off', 'message': 'off'})

    monkeypatch.setattr(reprocess_job, 'start_job', refuse)
    with pytest.raises(RequestRejectedError):
        await _run(_ctx(['expressions']))
