"""``backup_run`` around the run itself: what it does with rows a stopped run left, and when it refuses. The
database and the repository are stand-ins; the statements are in ``tests/db``."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from jobs_fakes import FakeJobContext

from src.clients.restic import ResticFailedError, Snapshot
from src.domain.job_failure import JobFailedError
from src.services.backup import runs, sources
from src.tasks.runtime.context import JobContext
from src.utils import maintenance_state
from tests._fake_args import fake_as


if TYPE_CHECKING:
    import pytest


RUN = uuid.uuid4()
TARGET_ID = uuid.uuid4()


def _snapshot(number: int, tag: str, *paths: str) -> Snapshot:
    return Snapshot(
        id=f'{number:08x}',
        time=dt.datetime(2026, 12, 1, 3, number, tzinfo=dt.UTC),
        tags=('op', f'run:{RUN}', tag),
        paths=paths,
        hostname='openprocessor',
    )


COMPLETE = [
    _snapshot(1, 'db', '/op.dump'),
    _snapshot(2, 'files', f'/scratch/jobs/{uuid.uuid4()}/manifest'),
]


class Repo:
    def __init__(self, held: list[Snapshot] | Exception) -> None:
        self.held = held

    def unlock(self, *, timeout_s: float) -> None:
        pass

    def snapshots(self, *, timeout_s: float, tags: Any = ()) -> list[Snapshot]:
        if isinstance(self.held, Exception):
            raise self.held
        return self.held


class Context(FakeJobContext):
    @contextlib.asynccontextmanager
    async def session(self) -> Any:
        yield None


def _run_job(monkeypatch: pytest.MonkeyPatch, repo: Repo, *, held: bool = False) -> list[str]:
    """Run the job up to its source planning, which fails; what it did to the rows, in order."""
    log: list[str] = []
    target = SimpleNamespace(
        target_key=1, target_id=TARGET_ID, include_sources=[], name='local', kind='local'
    )

    async def get_by_id(_session: Any, _id: Any) -> Any:
        return target

    async def nothing(*_args: Any, **_kwargs: Any) -> Any:
        return {}

    async def no_models() -> list[Any]:
        return []

    def recorded(name: str) -> Any:
        async def call(*_args: Any, **_kwargs: Any) -> int:
            log.append(name)
            return 0

        return call

    async def reconcile(client: Any, _key: int) -> None:
        points, _present = await runs.reconcile.read_points(client)
        log.append('adopt:' + ','.join(str(p.run_id) for p in points))

    def no_sources(*_args: Any) -> Any:
        raise sources.SourcesError('stop here')

    monkeypatch.setattr(runs.targets_repo, 'get_by_id', get_by_id)
    monkeypatch.setattr(runs.targets_repo, 'sources_by_id', nothing)
    monkeypatch.setattr(runs.runs_repo, 'fail_stale', recorded('fail_stale'))
    monkeypatch.setattr(runs.runs_repo, 'insert_running', recorded('insert_running'))
    monkeypatch.setattr(runs.runs_repo, 'last_bytes_added', nothing)
    monkeypatch.setattr(runs.runs_repo, 'finish', recorded('finish'))
    monkeypatch.setattr(runs.reconcile, 'reconcile', reconcile)
    monkeypatch.setattr(runs.model_registry, 'all_live', no_models)
    monkeypatch.setattr(runs.sources, 'source_env', lambda *_a: SimpleNamespace(store_dir=None))
    monkeypatch.setattr(runs.sources, 'plan_sources', no_sources)
    monkeypatch.setattr(runs.targets, 'restic_client_for', lambda _t: repo)
    monkeypatch.setattr(maintenance_state, 'restore_held', lambda: held)

    context = fake_as(JobContext, Context({'target_id': str(TARGET_ID)}))
    with contextlib.suppress(JobFailedError):
        asyncio.run(runs.run_backup_job(context))
    return log


def test_a_complete_run_left_running_is_adopted_before_the_rest_is_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that died, or a database that dropped, after the last pass: the repository holds the run."""
    log = _run_job(monkeypatch, Repo(COMPLETE))
    assert log[:3] == [f'adopt:{RUN}', 'fail_stale', 'insert_running']


def test_rows_stay_running_while_the_repository_cannot_say_what_it_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = _run_job(monkeypatch, Repo(ResticFailedError('gone', exit_code=1)))
    assert 'fail_stale' not in log
    assert log[0] == 'insert_running'


def test_a_backup_is_refused_while_a_restore_holds_the_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _run_job(monkeypatch, Repo(COMPLETE), held=True) == []
