"""The ``library_bulk_op`` handler binds its project: the undo of a person's operation takes the
people lock by the bound project's key, and a worker has no request to bind it."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.project_context import current_project
from src.services.library import operations


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord

pytestmark = (
    pytest.mark.unbound
)  # a worker has no request: the handler must bind the project itself

PROJECT = uuid.uuid4()
OP = uuid.uuid4()


def _ctx(action: str) -> Any:
    return SimpleNamespace(
        job_id=uuid.uuid4(),
        project_id=PROJECT,
        project_slug='home',
        params={'op_id': str(OP), 'action': action},
        cancelled=lambda: False,
    )


def test_an_undo_runs_with_the_project_bound(
    monkeypatch: pytest.MonkeyPatch, job_registry: ProjectRecord
) -> None:
    async def undo(_project: uuid.UUID, _op: uuid.UUID, *, ctx: Any) -> Any:
        assert current_project().record is job_registry
        return SimpleNamespace(withdrawn=4, cancelled=False)

    async def operation(_project: uuid.UUID, _op: str) -> Any:
        assert current_project().record is job_registry
        return SimpleNamespace(kind='trash')

    monkeypatch.setattr(operations, '_operation', operation)
    monkeypatch.setattr(operations, 'undo_gallery_operation', undo)
    result = asyncio.run(operations.run_bulk_job(_ctx('undo')))
    assert result == {'n_photos': 4, 'complete': True, 'sentence': None}


def test_a_continued_act_runs_with_the_project_bound(
    monkeypatch: pytest.MonkeyPatch, job_registry: ProjectRecord
) -> None:
    async def carry_on(_project: uuid.UUID, _op: uuid.UUID, *, cancelled: Any) -> Any:
        assert current_project().record is job_registry
        return SimpleNamespace(n_photos=9, changes=2, complete=True)

    monkeypatch.setattr(operations.photo_acts, 'continue_bulk_op', carry_on)
    result = asyncio.run(operations.run_bulk_job(_ctx('continue')))
    assert result == {'n_photos': 9, 'changes': 2, 'complete': True}
