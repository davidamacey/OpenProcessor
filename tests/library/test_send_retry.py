"""A send that is tried again. The new job needs its own ``combine_runs`` row (the sweep finds a live
build by it, and provenance references it), and a send writes only into a project that ends active.

Offline: the registry, the rows and the job start are fakes; the service and job functions are the real ones.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.jobs import queue_controls
from src.services.library import send_to_project as send
from src.services.projects.combine import job
from tests._fake_args import fake_session


LIBRARY = SimpleNamespace(id=uuid.UUID(int=1), slug='lib', status='active')
RUN_DOCUMENT: dict[str, Any] = {'per_source': {}}


@pytest.mark.parametrize('status', ['failed', 'deleting'])
def test_a_send_writes_nothing_into_a_target_that_does_not_end_active(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    async def build(_slug: str, _settings: str | None) -> None:
        return None

    async def lookup(_slug: str) -> Any:
        return SimpleNamespace(slug='cars', status=status)

    monkeypatch.setattr(job, '_build_target', build)
    monkeypatch.setattr(job, '_lookup', lookup)
    with pytest.raises(job.CombineJobError, match=status):
        asyncio.run(job._made_active('cars'))


class _Retry:
    """``retry_job`` over one failed ``library_send`` job."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *, target_status: str = 'active', run: bool = True
    ) -> None:
        target = SimpleNamespace(id=uuid.UUID(int=2), slug='cars', status=target_status)
        failed = SimpleNamespace(
            id=uuid.UUID(int=10),
            kind='library_send',
            status='failed',
            scope=None,
            params={'target_slug': 'cars'},
        )
        self.started: list[Any] = []
        self.rows: list[dict[str, Any]] = []

        @contextlib.asynccontextmanager
        async def tx(_session: Any, _project: Any) -> Any:
            yield

        async def start(_s: Any, kind: str, _p: Any, **kw: Any) -> Any:
            self.started.append(kind)
            if kw.get('with_rows') is not None:
                await kw['with_rows'](fake_session(), SimpleNamespace(id=uuid.UUID(int=11)))
            return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=11)))

        async def find(_s: Any, job_id: uuid.UUID) -> Any:
            assert job_id == failed.id
            if not run:
                return None
            return SimpleNamespace(target_project_id=target.id, document=RUN_DOCUMENT)

        async def insert_rows(_s: Any, new: Any, **kw: Any) -> None:
            self.rows.append({'job': new.id, **kw})

        async def lookup(slug: str) -> Any:
            return target if slug == 'cars' else None

        async def run_sync(fn: Any) -> Any:
            return fn(None)

        monkeypatch.setattr(queue_controls, 'project_tx', tx)
        monkeypatch.setattr(queue_controls.jobs_repo, 'get', lambda _s, _j, _p=None: failed)
        monkeypatch.setattr(queue_controls, 'start_job', start)
        monkeypatch.setattr(send.runs, 'find', find)
        monkeypatch.setattr(send.runs, 'insert_rows', insert_rows)
        monkeypatch.setattr(send, '_library_record', lambda _p: LIBRARY)
        monkeypatch.setattr(send, 'get_project_registry', lambda: SimpleNamespace(lookup=lookup))
        self.session = SimpleNamespace(run_sync=run_sync)
        self.target = target

    def run(self) -> Any:
        return asyncio.run(
            queue_controls.retry_job(fake_session(self.session), LIBRARY.id, uuid.UUID(int=10))
        )


def test_a_retried_send_gets_its_own_run_row(monkeypatch: pytest.MonkeyPatch) -> None:
    retry = _Retry(monkeypatch)
    retry.run()
    assert retry.rows == [
        {
            'job': uuid.UUID(int=11),
            'target': retry.target,
            'sources': [LIBRARY],
            'holdout': 'none',
            'document': RUN_DOCUMENT,
        }
    ]


@pytest.mark.parametrize(('status', 'run'), [('failed', True), ('active', False)])
def test_a_send_that_cannot_copy_again_is_refused_and_queues_nothing(
    monkeypatch: pytest.MonkeyPatch, status: str, run: bool
) -> None:
    retry = _Retry(monkeypatch, target_status=status, run=run)
    with pytest.raises(RequestRejectedError) as refused:
        retry.run()
    assert refused.value.status_code == 409
    assert 'Send the photos again' in str(refused.value.detail)
    assert retry.started == []
