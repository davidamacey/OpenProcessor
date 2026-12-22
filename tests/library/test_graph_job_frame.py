"""The graph build as a job, without a database: ``library_graph_build`` binds the library, reads the profile
and the persons a rule excludes, runs the stages in their order and reports their counts. With no stage
registered it runs and reports zeros; a cancelled job stops between stages; a rule that cannot be read stops
the whole build before any stage writes (fail closed)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg.errors
import pytest
from sqlalchemy.exc import DBAPIError

from src.config.job_kinds import KINDS
from src.config.job_kinds.kind import NIGHT_WAIT_S
from src.config.task_routes import ROUTES
from src.domain.graph_model import StageResult
from src.domain.job_failure import JobFailedError
from src.schemas.curation.memories_profile import GraphProfile
from src.services.library.graph import job, stages
from src.services.library.graph.scope import QUERY_CANCELED


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

PROJECT = uuid.UUID(int=11)
TODAY = dt.date(2026, 12, 4)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Progress:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str, dict[str, Any]]] = []

    async def __call__(self, done: int, total: int, label: str, detail: dict[str, Any]) -> None:
        self.calls.append((done, total, label, dict(detail)))


def _ctx(
    cancelled: Callable[[], bool] = lambda: False, params: dict[str, Any] | None = None
) -> Any:
    return SimpleNamespace(
        params=params or {}, cancelled=cancelled, progress=_Progress(), job_id=uuid.UUID(int=1)
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The job's reads replaced: a bound project, the default profile, no excluded persons, a fixed day."""
    seen = SimpleNamespace(analysers=[], contexts=[], excluded=frozenset({4, 8}))

    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    async def profile(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(graph=GraphProfile())

    async def today(*_a: Any, **_k: Any) -> dt.date:
        return TODAY

    async def excluded(*_a: Any, **_k: Any) -> frozenset[int]:
        return seen.excluded

    async def analyser(_session: Any, *, stage: str, version: str, params: Any) -> int:
        seen.analysers.append((stage, version, params))
        return 100 + len(seen.analysers)

    monkeypatch.setattr(job, 'bound_job_project', bound)
    monkeypatch.setattr(job, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(job, 'load_profile', profile)
    monkeypatch.setattr(job, 'local_today', today)
    monkeypatch.setattr(job, 'excluded_persons', excluded)
    monkeypatch.setattr(job, 'graph_analyser', analyser)
    monkeypatch.setattr(job, 'project_tx', lambda session, _p: session)
    monkeypatch.setattr(job, 'graph_tx', lambda _p: _Session())
    return seen


def _register(monkeypatch: pytest.MonkeyPatch, *names: str, ran: list[str] | None = None) -> None:
    async def make(name: str, ctx: stages.StageContext) -> StageResult:
        if ran is not None:
            ran.append(name)
        return StageResult(written=2, deleted=1, unchanged=3)

    def stage(name: str) -> stages.Stage:
        async def run(ctx: stages.StageContext) -> StageResult:
            return await make(name, ctx)

        return run

    monkeypatch.setattr(stages, 'STAGES', tuple((n, stage(n)) for n in names))
    monkeypatch.setattr(stages, 'VERSIONS', tuple((n, '1') for n in names))


def test_with_no_stage_registered_the_job_runs_and_reports_zeros(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch)
    ctx = _ctx()
    result = asyncio.run(job.run_graph_job(ctx))
    assert result == {'scope': 'full', 'stages': {}, 'written': 0, 'deleted': 0, 'unchanged': 0}
    assert ctx.progress.calls == []
    assert world.analysers == []


def test_the_stages_run_in_their_order_each_with_its_own_analyser_and_the_reads_of_the_job(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    contexts: list[stages.StageContext] = []

    async def make(name: str, ctx: stages.StageContext) -> StageResult:
        ran.append(name)
        contexts.append(ctx)
        return StageResult(written=2, deleted=1, unchanged=3)

    def stage(name: str) -> stages.Stage:
        async def run(ctx: stages.StageContext) -> StageResult:
            return await make(name, ctx)

        return run

    names = ('presence', 'copresence', 'places', 'groups', 'holidays')
    monkeypatch.setattr(stages, 'STAGES', tuple((n, stage(n)) for n in names))
    monkeypatch.setattr(stages, 'VERSIONS', tuple((n, f'v-{n}') for n in names))
    ctx = _ctx()
    result = asyncio.run(job.run_graph_job(ctx))
    assert ran == list(names)
    assert [s for s, _v, _p in world.analysers] == list(names)
    assert [v for _s, v, _p in world.analysers] == [f'v-{n}' for n in names]
    assert [c.analyser_id for c in contexts] == [101, 102, 103, 104, 105]
    first = contexts[0]
    assert (first.project, first.today, first.excluded) == (PROJECT, TODAY, frozenset({4, 8}))
    assert first.profile == GraphProfile()
    assert callable(first.cancelled)
    assert result['written'] == 10
    assert result['deleted'] == 5
    assert result['unchanged'] == 15
    assert result['stages']['presence'] == {'written': 2, 'deleted': 1, 'unchanged': 3}
    assert [(c[0], c[1], c[2]) for c in ctx.progress.calls] == [
        (i + 1, 5, 'graph') for i in range(5)
    ]


def test_the_analyser_of_a_stage_is_named_by_the_profile_numbers_so_a_tuning_run_rewrites_its_rows(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, 'presence')
    asyncio.run(job.run_graph_job(_ctx()))
    assert world.analysers[0][2] == GraphProfile().model_dump(mode='json')


def test_a_job_cancelled_between_stages_stops_and_says_so(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    _register(monkeypatch, 'presence', 'copresence', 'places', ran=ran)
    flags = iter([False, True, True, True, True])
    result = asyncio.run(job.run_graph_job(_ctx(lambda: next(flags))))
    assert ran == ['presence']
    assert result['stopped'] == 'cancelled'
    assert list(result['stages']) == ['presence']


def test_a_job_cancelled_before_the_first_stage_runs_none(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    _register(monkeypatch, 'presence', ran=ran)
    result = asyncio.run(job.run_graph_job(_ctx(lambda: True)))
    assert ran == []
    assert result['stopped'] == 'cancelled'


def test_the_people_scope_runs_only_the_stages_a_person_edit_changes(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    _register(monkeypatch, 'presence', 'copresence', 'places', 'groups', 'holidays', ran=ran)
    result = asyncio.run(job.run_graph_job(_ctx(params={'scope': 'people'})))
    assert ran == ['presence', 'copresence', 'groups']
    assert result['scope'] == 'people'


def test_an_unknown_scope_is_refused_before_anything_is_read(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, 'presence')
    with pytest.raises(ValueError, match='scope'):
        asyncio.run(job.run_graph_job(_ctx(params={'scope': 'everything'})))
    assert world.analysers == []


def test_a_stage_without_a_version_stops_the_build_before_it_runs(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    _register(monkeypatch, 'presence', ran=ran)
    monkeypatch.setattr(stages, 'VERSIONS', ())
    with pytest.raises(ValueError, match='presence'):
        asyncio.run(job.run_graph_job(_ctx()))
    assert ran == []


def test_rules_that_cannot_be_read_stop_the_build_before_any_stage_writes(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    _register(monkeypatch, 'presence', ran=ran)

    async def broken(*_a: Any, **_k: Any) -> frozenset[int]:
        msg = 'the rules cannot be read'
        raise RuntimeError(msg)

    monkeypatch.setattr(job, 'excluded_persons', broken)
    with pytest.raises(RuntimeError, match='cannot be read'):
        asyncio.run(job.run_graph_job(_ctx()))
    assert ran == []
    assert world.analysers == []


def test_a_stored_profile_that_no_longer_fits_stops_the_build(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, 'presence')

    async def broken(*_a: Any, **_k: Any) -> Any:
        msg = 'the stored memories_profile no longer fits its model'
        raise RuntimeError(msg)

    monkeypatch.setattr(job, 'load_profile', broken)
    with pytest.raises(RuntimeError, match='no longer fits'):
        asyncio.run(job.run_graph_job(_ctx()))


def test_the_job_kind_is_one_build_a_project_under_the_graph_lease() -> None:
    kind = KINDS['library_graph_build']
    assert kind.task_name == 'op.library_graph.run'
    assert kind.project_scope == 'project'
    assert kind.exclusive_group == 'library_graph'
    assert kind.auto_resume is True
    assert (kind.soft_limit_s, kind.hard_limit_s, kind.max_queue_wait_s) == (
        30 * 60,
        35 * 60,
        NIGHT_WAIT_S,
    )
    assert ROUTES[kind.task_name] == kind.queue


def _failing(error: Exception, ran: list[str]) -> stages.Stage:
    async def run(_ctx: stages.StageContext) -> StageResult:
        ran.append('failing')
        raise DBAPIError('SELECT 1', {}, error)

    return run


def test_a_statement_the_database_cancels_ends_the_build_with_its_own_code_and_no_statement_text(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(
        stages,
        'STAGES',
        (
            ('presence', _register_stage(ran)),
            ('copresence', _failing(psycopg.errors.QueryCanceled(), ran)),
        ),
    )
    monkeypatch.setattr(stages, 'VERSIONS', (('presence', '1'), ('copresence', '1')))
    with pytest.raises(JobFailedError) as caught:
        asyncio.run(job.run_graph_job(_ctx()))
    assert caught.value.code == QUERY_CANCELED == 'query_canceled'
    assert 'copresence' in str(caught.value)
    assert 'SELECT' not in str(caught.value)
    assert ran == ['presence', 'failing']


def test_any_other_database_error_still_ends_the_build_as_it_was_raised(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(
        stages, 'STAGES', (('presence', _failing(psycopg.errors.UniqueViolation(), ran)),)
    )
    monkeypatch.setattr(stages, 'VERSIONS', (('presence', '1'),))
    with pytest.raises(DBAPIError):
        asyncio.run(job.run_graph_job(_ctx()))


def _register_stage(ran: list[str]) -> stages.Stage:
    async def run(_ctx: stages.StageContext) -> StageResult:
        ran.append('presence')
        return StageResult(written=0, deleted=0, unchanged=0)

    return run
