"""The ``library_bulk_op`` handler binds its project: the undo of a person's operation takes the
people lock by the bound project's key, and a worker has no request to bind it."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.job_kinds import KINDS
from src.config.project_context import current_project
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.services.library import annotations as photo_acts, operations
from src.services.record import human


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord

pytestmark = (
    pytest.mark.unbound
)  # a worker has no request: the handler must bind the project itself

PROJECT = uuid.uuid4()
OP = uuid.uuid4()


def test_a_bulk_act_waits_on_the_queue_a_person_waits_on_and_for_a_day() -> None:
    kind = KINDS['library_bulk_op']
    assert kind.queue == TaskQueues.INTERACTIVE
    assert ROUTES[kind.task_name] == TaskQueues.INTERACTIVE
    assert kind.max_queue_wait_s == 24 * 3600


class _Chunks:
    """``continue_bulk_op`` over fakes: two chunks of a trash of three photos, and the row's status."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, status: str = 'writing') -> None:
        self.written: list[list[int]] = []
        self.saved: list[dict[str, Any]] = []
        chunks = {None: ((1, 2), 'next'), 'next': ((3,), None)}
        row = SimpleNamespace(
            kind='trash',
            status='writing',
            params={
                'set': {},
                'selection': {'image_ids': [str(uuid.uuid4())]},
                'selected': 3,
                'watermark': 9,
                'cursor': None,
                'n_photos': 0,
                'changes': {},
            },
        )

        @asynccontextmanager
        async def scope(*_args: Any) -> Any:
            yield object()

        async def get(*_args: Any) -> Any:
            return row

        async def first_chunk(*_args: Any, after: str | None, **_kw: Any) -> Any:
            keys, then = chunks[after]
            return SimpleNamespace(photo_keys=keys, after=then)

        async def write(_session: Any, _project: Any, _act: Any, keys: list[int], _op: Any) -> Any:
            self.written.append(keys)
            tally = photo_acts.Tally()
            tally.add({k: {'trashed': None} for k in keys})
            return tally

        async def save(*_args: Any, **kw: Any) -> None:
            self.saved.append(kw)

        async def locked(*_args: Any) -> str:
            return status

        monkeypatch.setattr(photo_acts, 'async_session_factory', lambda: scope)
        monkeypatch.setattr(photo_acts, 'project_tx', scope)
        monkeypatch.setattr(photo_acts, 'get_label_operation', get)
        monkeypatch.setattr(photo_acts, 'first_chunk', first_chunk)
        monkeypatch.setattr(photo_acts, 'write_photo_chunk', write)
        monkeypatch.setattr(photo_acts, 'save_label_operation', save)
        monkeypatch.setattr(human, 'lock_label_operation_status', locked)


def test_a_bulk_job_reports_how_many_of_its_photos_it_has_walked(
    monkeypatch: pytest.MonkeyPatch, job_registry: ProjectRecord
) -> None:
    fakes = _Chunks(monkeypatch)
    reports: list[tuple[int, int | None, str | None]] = []

    async def progress(done: int, total: int | None = None, stage: str | None = None) -> None:
        reports.append((done, total, stage))

    ctx = _ctx('act')
    ctx.progress = progress
    result = asyncio.run(operations.run_bulk_job(ctx))
    assert result == {'n_photos': 3, 'changes': {'trashed': 3}, 'complete': True}
    assert reports == [(2, 3, 'changing'), (3, 3, 'changing')]
    assert [s['params']['walked'] for s in fakes.saved] == [2, 3]


@pytest.mark.parametrize('status', ['undoing', 'undone'])
def test_a_writer_that_is_still_going_writes_nothing_once_the_operation_is_undone(
    monkeypatch: pytest.MonkeyPatch, job_registry: ProjectRecord, status: str
) -> None:
    fakes = _Chunks(monkeypatch, status=status)
    outcome = asyncio.run(photo_acts.continue_bulk_op(PROJECT, OP, cancelled=lambda: False))
    assert outcome.complete is False
    assert (fakes.written, fakes.saved) == ([], [])


def _ctx(action: str) -> Any:
    return SimpleNamespace(
        job_id=uuid.uuid4(),
        project_id=PROJECT,
        project_slug='home',
        params={'op_id': str(OP), 'action': action},
        cancelled=lambda: False,
        progress=None,
    )


def test_an_undo_runs_with_the_project_bound(
    monkeypatch: pytest.MonkeyPatch, job_registry: ProjectRecord
) -> None:
    async def undo(_project: uuid.UUID, _op: uuid.UUID, *, ctx: Any, total: int | None) -> Any:
        assert total == 4
        assert current_project().record is job_registry
        return SimpleNamespace(withdrawn=4, cancelled=False)

    async def operation(_project: uuid.UUID, _op: str) -> Any:
        assert current_project().record is job_registry
        return SimpleNamespace(kind='trash', params={'changes': {'trashed': 4}})

    monkeypatch.setattr(operations, '_operation', operation)
    monkeypatch.setattr(operations, 'undo_gallery_operation', undo)
    result = asyncio.run(operations.run_bulk_job(_ctx('undo')))
    assert result == {'n_photos': 4, 'complete': True, 'sentence': None}


def test_a_continued_act_runs_with_the_project_bound(
    monkeypatch: pytest.MonkeyPatch, job_registry: ProjectRecord
) -> None:
    async def carry_on(
        _project: uuid.UUID, _op: uuid.UUID, *, cancelled: Any, progress: Any
    ) -> Any:
        assert current_project().record is job_registry
        return SimpleNamespace(n_photos=9, changes=2, complete=True)

    monkeypatch.setattr(operations.photo_acts, 'continue_bulk_op', carry_on)
    result = asyncio.run(operations.run_bulk_job(_ctx('continue')))
    assert result == {'n_photos': 9, 'changes': 2, 'complete': True}
