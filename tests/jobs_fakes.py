"""The job context a handler test hands to a job body, in place of the Celery wrapper's.

:class:`FakeJobContext` has the surface of ``src.tasks.runtime.context.JobContext`` that the job
bodies use, and records what they write: ``checkpoints`` (the cursors, as written), ``progress_calls``
(each call's positional arguments) and ``paused_for``. The control reads are counted on the
checkpoints: ``cancel_after``, ``pause_after`` and ``slice_after`` (a test may set them after
construction) turn ``cancelled()``, ``paused()`` and ``slice_due()`` true once that many checkpoints
were written; :meth:`cancel_now` cancels at once. Its ``session()`` yields a placeholder object;
:class:`DbJobContext` yields a real project-scoped session for the tests that run on the database.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping


class FakeJobContext:
    def __init__(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        job_id: uuid.UUID | None = None,
        project_id: uuid.UUID | None = None,
        project_slug: str = 'p',
        resume_from: Any = None,
        cancel_after: int | None = None,
        pause_after: int | None = None,
        slice_after: int | None = None,
    ) -> None:
        self.params: Mapping[str, Any] = {} if params is None else params
        self.job_id = job_id or uuid.uuid4()
        self.project_id = project_id or uuid.uuid4()
        self.project_slug = project_slug
        self.server = 'test-host'
        self.resume_from = resume_from
        self.cancel_after = cancel_after
        self.pause_after = pause_after
        self.slice_after = slice_after
        self.checkpoints: list[Any] = []
        self.progress_calls: list[tuple[Any, ...]] = []
        self.paused_for: str | None = None
        self._cancelled = False

    def _after(self, count: int | None) -> bool:
        return count is not None and len(self.checkpoints) >= count

    def cancel_now(self) -> None:
        self._cancelled = True

    def cancelled(self) -> bool:
        return self._cancelled or self._after(self.cancel_after)

    def paused(self) -> bool:
        return self._after(self.pause_after)

    def slice_due(self) -> bool:
        return self._after(self.slice_after)

    async def checkpoint(self, cursor: Any) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, *args: Any, **_kw: Any) -> None:
        self.progress_calls.append(args)

    async def request_pause(self, reason: str) -> None:
        self.paused_for = reason

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        yield object()


class DbJobContext(FakeJobContext):
    """A context whose ``session()`` is a real project-scoped session, so the rows a handler reads
    and writes are real."""

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        from src.db.session import async_session_factory, project_tx

        async with async_session_factory()() as session, project_tx(session, self.project_id):
            yield session
