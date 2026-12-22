"""A send erases the copies of a video erased while its stills landed, once per such video's page. Each
pass needs a ``running`` row of its own: the claim log lets rows go only while the erasure's row runs, and
the row of the pass before is ``done``.

Offline: the rows, the copy plan and the chunk erase are fakes. The same over real rows, with a person's
claim on each copy, is in ``test_erasure_copies.py`` (marker ``db``).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.services.erasure import copies, kept, runner


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    import pytest

JOB, LIBRARY, WORKSPACE = uuid.UUID(int=1), uuid.UUID(int=2), uuid.UUID(int=3)


def test_each_pass_of_a_job_erases_under_a_running_row_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table: list[Any] = []
    erased: list[tuple[int, str, tuple[int, ...]]] = []

    @contextlib.asynccontextmanager
    async def session() -> AsyncIterator[object]:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _reason: str) -> AsyncIterator[None]:
        yield

    async def open_job(
        _s: Any, job_id: uuid.UUID, project_id: uuid.UUID, _kind: str, **kw: Any
    ) -> Any:
        one_pass = kw.get('photo_keys') is not None or kw.get('running_only', False)
        for row in table:
            same = (row.job_id, row.project_id) == (job_id, project_id)
            if same and (not one_pass or row.state == 'running'):
                return row
        table.append(
            SimpleNamespace(id=len(table), job_id=job_id, project_id=project_id, state='running')
        )
        return table[-1]

    async def plan(_s: Any, _library: Any, ids: Sequence[uuid.UUID]) -> list[copies.Layer]:
        key = ids[0].int
        copy = copies.Copy(WORKSPACE, 'cars', key, ids[0], True, 'lib')
        projects: Any = {WORKSPACE: SimpleNamespace(id=WORKSPACE, slug='cars')}
        keep = kept.KeptPlan(kept.kept_answer({}), {})
        return [copies.Layer({'lib': (ids[0],)}, projects, (copy,), keep)]

    async def chunk(_project: Any, row: Any, keys: tuple[int, ...], _gate: Any) -> Any:
        erased.append((row.id, row.state, keys))
        return row

    async def project_of(_id: uuid.UUID) -> Any:
        return SimpleNamespace(id=LIBRARY, slug='lib')

    async def finish(job_id: uuid.UUID, _kind: str) -> None:
        for row in table:
            row.state = 'done'

    monkeypatch.setattr(copies, 'async_session_factory', lambda: session)
    monkeypatch.setattr(copies, 'deployment_tx', tx)
    monkeypatch.setattr(copies, 'plan_copies', plan)
    monkeypatch.setattr(copies.repo, 'open_job', open_job)
    monkeypatch.setattr(runner, 'erase_copy_chunk', chunk)
    monkeypatch.setattr(runner, 'project_of', project_of)
    monkeypatch.setattr(runner, 'finish', finish)

    async def two_passes() -> None:
        await runner.erase_copies_of(JOB, LIBRARY, [uuid.UUID(int=10)])
        await runner.erase_copies_of(JOB, LIBRARY, [uuid.UUID(int=20)])

    asyncio.run(two_passes())

    assert erased == [(0, 'running', (10,)), (1, 'running', (20,))]
