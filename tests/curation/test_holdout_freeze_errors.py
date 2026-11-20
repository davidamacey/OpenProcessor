"""The freeze service fails closed and types its refusals; a freeze a crash cut short is continued.

The statements run in ``tests/db/test_holdout_freeze.py``; here the repository functions are
replaced, so the service's own decisions are what is tested.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from src.db.repos.near_dup_holdout import NO_CLASS_STRATUM, CohortRow, FreezeBusyError
from src.services.curation import holdout_freeze as svc
from src.services.near_duplicates.holdout import Closure


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


_NO_SESSION: Any = None
PROJECT = uuid.uuid4()
FREEZE = SimpleNamespace(id=uuid.uuid4(), snapshot_storage_key='holdout/freeze.json')
SNAPSHOT = {
    'crop_ids': ['a', 'b'],
    'n_frozen': 2,
    'test_holdout_sha': 'sha',
    'per_class_counts': {'1': 2},
    'cohort_spec': {'moved_by_near_dup': 0, 'percent': 10},
}


@asynccontextmanager
async def _tx(_session: Any, _project: uuid.UUID) -> AsyncIterator[None]:
    yield


def _rows(class_id: int, n: int, *, first_key: int = 1) -> list[CohortRow]:
    return [CohortRow(first_key + i, class_id, f'c{class_id}_{i:03d}') for i in range(n)]


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A project with no freeze, no held-out item and an empty cohort; each test sets what it needs."""
    fakes = SimpleNamespace(
        total=AsyncMock(return_value=0),
        page=AsyncMock(return_value=[]),
        current=AsyncMock(return_value=None),
        operation=AsyncMock(return_value=None),
        hold=AsyncMock(),
        write_act=AsyncMock(),
        closure=AsyncMock(),
        freeze_row=AsyncMock(),
    )
    monkeypatch.setattr(svc, 'project_tx', _tx)
    monkeypatch.setattr(svc, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(svc, 'holdout_total', fakes.total)
    monkeypatch.setattr(svc, 'cohort_page', fakes.page)
    monkeypatch.setattr(svc, 'current_holdout_freeze', fakes.current)
    monkeypatch.setattr(svc, 'get_label_operation', fakes.operation)
    monkeypatch.setattr(svc, 'hold_freeze', fakes.hold)
    monkeypatch.setattr(svc, 'write_act', fakes.write_act)
    monkeypatch.setattr(svc, 'leak_closure', fakes.closure)
    monkeypatch.setattr(svc, 'freeze_holdout', fakes.freeze_row)
    return fakes


def _writing(repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The state a crash leaves: the current freeze, its operation still ``writing``."""
    repo.current.return_value = FREEZE
    repo.operation.return_value = SimpleNamespace(status='writing', params={'freeze_id': 'x'})
    monkeypatch.setattr(svc, '_read_snapshot', lambda _key: SNAPSHOT)


@pytest.mark.asyncio
async def test_an_existing_holdout_refuses_a_rerun_without_force(repo: SimpleNamespace) -> None:
    repo.total.return_value = 3
    with pytest.raises(svc.HoldoutExistsError):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=False)
    repo.page.assert_not_called()
    repo.freeze_row.assert_not_called()


@pytest.mark.asyncio
async def test_an_unanswerable_guard_refuses_the_freeze(repo: SimpleNamespace) -> None:
    repo.total.side_effect = RuntimeError('connection refused')
    with pytest.raises(RuntimeError, match='connection refused'):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=False)
    repo.page.assert_not_called()
    repo.freeze_row.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_cohort_read_refuses_the_freeze_and_force_skips_the_guard(
    repo: SimpleNamespace,
) -> None:
    repo.total.side_effect = AssertionError('force must not count')
    repo.page.side_effect = RuntimeError('connection refused')
    with pytest.raises(RuntimeError, match='connection refused'):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=True)
    repo.freeze_row.assert_not_called()


@pytest.mark.asyncio
async def test_an_empty_cohort_freezes_nothing(repo: SimpleNamespace) -> None:
    with pytest.raises(svc.EmptyHoldoutCohortError, match='refusing to freeze nothing'):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=True)
    repo.freeze_row.assert_not_called()
    repo.write_act.assert_not_called()


@pytest.mark.asyncio
async def test_a_busy_freeze_row_answers_in_progress(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _writing(repo, monkeypatch)
    repo.hold.side_effect = FreezeBusyError
    with pytest.raises(svc.FreezeInProgressError):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=False)
    repo.write_act.assert_not_called()


@pytest.mark.asyncio
async def test_a_freeze_cut_short_resumes_over_its_stored_set_without_selecting(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _writing(repo, monkeypatch)
    repo.total.side_effect = AssertionError('a resume never asks for the guard')

    result = await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=False)

    repo.page.assert_not_called()
    repo.freeze_row.assert_not_called()
    [call] = repo.write_act.await_args_list
    assert call.args[:3] == (PROJECT, FREEZE.id, ['a', 'b'])
    assert call.kwargs['params'] == {'freeze_id': 'x'}
    assert (result.n_frozen, result.test_holdout_sha) == (2, 'sha')


@pytest.mark.asyncio
async def test_a_finished_freeze_is_not_written_again(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The current freeze is ``written`` and a holdout exists: a POST without force is refused."""
    repo.current.return_value = FREEZE
    repo.operation.return_value = SimpleNamespace(status='written', params={})
    repo.total.return_value = 2
    with pytest.raises(svc.HoldoutExistsError):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=False)
    repo.write_act.assert_not_called()


@pytest.mark.asyncio
async def test_an_item_with_no_class_is_a_cohort_of_its_own(repo: SimpleNamespace) -> None:
    """Items with no class are frozen as their own stratum (-1), never dropped (ruling 15)."""
    pages = [_rows(1, 6) + _rows(NO_CLASS_STRATUM, 6, first_key=7), []]
    repo.page.side_effect = pages
    by_class = await svc._cohort(_NO_SESSION, PROJECT)

    assert sorted(by_class) == [NO_CLASS_STRATUM, 1]
    assert len(by_class[NO_CLASS_STRATUM]) == 6


@pytest.mark.asyncio
async def test_a_database_error_opening_the_freeze_writes_no_claim(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The freeze row, its operation and the stored set come first, in one transaction; when that
    fails no item is touched and nothing is left to continue."""
    repo.page.side_effect = [_rows(1, 6), []]
    repo.closure.return_value = Closure((), None, None)
    repo.freeze_row.side_effect = RuntimeError('database down')
    monkeypatch.setattr(svc, 'write_freeze_snapshot', lambda **_kw: 'holdout/freeze.json')
    monkeypatch.setattr(svc, 'queue_on_project', AsyncMock())
    opened = AsyncMock()
    monkeypatch.setattr(svc, 'open_operation', opened)

    with pytest.raises(RuntimeError, match='database down'):
        await svc.freeze_test_holdout(_NO_SESSION, percent=10, force=False)

    opened.assert_not_called()
    repo.write_act.assert_not_called()


@pytest.mark.asyncio
async def test_the_cohort_is_read_in_key_pages_until_one_is_empty(repo: SimpleNamespace) -> None:
    repo.page.side_effect = [_rows(1, 3), _rows(2, 2, first_key=4), []]

    by_class = await svc._cohort(_NO_SESSION, PROJECT)

    assert [c.kwargs['after'] for c in repo.page.await_args_list] == [0, 3, 5]
    assert {k: len(v) for k, v in by_class.items()} == {1: 3, 2: 2}
