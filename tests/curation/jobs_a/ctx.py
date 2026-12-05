"""A job context over the real database for handler tests: only the Celery wrapper is replaced.

``FakeCtx`` is :class:`jobs_fakes.DbJobContext` with the signature the family handler tests build it
with: its ``session()`` is a real project-scoped session, so ``job_items`` and records are real rows;
``checkpoint`` and ``progress`` are recorded (``progresses`` keeps ``(done, total, stage, counters)``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from jobs_fakes import DbJobContext


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping


class FakeCtx(DbJobContext):
    def __init__(
        self,
        project: uuid.UUID,
        job_id: uuid.UUID,
        params: Mapping[str, Any],
        *,
        resume_from: Any = None,
        cancel_after_checkpoints: int | None = None,
    ) -> None:
        super().__init__(
            params,
            job_id=job_id,
            project_id=project,
            resume_from=resume_from,
            cancel_after=cancel_after_checkpoints,
        )
        self.progresses: list[tuple[Any, ...]] = []

    async def progress(
        self,
        done: int,
        total: int | None = None,
        stage: str | None = None,
        counters: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> None:
        self.progresses.append((done, total, stage, dict(counters or {})))
