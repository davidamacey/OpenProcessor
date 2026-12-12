"""The queue rows of one source as the runner's ledger: claims and settlements in PostgreSQL."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos import ingest_sources as repo, jobs as jobs_repo
from src.db.repos.embedding_spaces import get_primary_space
from src.domain.embedding_spaces import Target
from src.services.curation.bulk_ingest.runner import ClaimedPath, OwnPhoto, RetryWait
from src.services.curation.bulk_ingest.source_queue import failure_row, path_of, stages_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session


class DbLedger:
    """Implements ``runner.FileLedger`` over sessions in the job's project scope.

    ``session`` is ``JobContext.session``: it opens a session on the task's engine and commits
    on a clean exit, so each claim and each settlement is one short transaction."""

    def __init__(
        self,
        session: Callable[[], AbstractAsyncContextManager[AsyncSession]],
        source_id: uuid.UUID,
        job_id: uuid.UUID,
        *,
        project_id: uuid.UUID,
        fencing_token: int,
    ) -> None:
        self._session = session
        self._source = source_id
        self._job = job_id
        self._project = project_id
        self._token = fencing_token

    async def remaining(self) -> int:
        async with self._session() as session:
            counts = await session.run_sync(lambda sync: repo.counts(sync, self._source))
        return counts['pending'] + counts['claimed'] + counts['failed']

    async def claim(self, limit: int) -> list[ClaimedPath]:
        async with self._session() as session:
            claimed = await session.run_sync(
                lambda sync: repo.claim(sync, self._source, self._job, limit)
            )
        return [
            ClaimedPath(c.file_key, path_of(c.file_key), stages_of(c.file_key)) for c in claimed
        ]

    async def settle(
        self,
        done: Sequence[tuple[str, str | None]],
        failed: Sequence[tuple[str, str, str]],
        retry_after_s: float | None = None,
        delta: Mapping[str, Any] | None = None,
    ) -> list[str]:
        failures = [failure_row(key, error, kind, retry_after_s) for key, error, kind in failed]
        async with self._session() as session:

            def write(sync: Session) -> list[str]:
                repo.mark_done(sync, self._source, self._job, list(done))
                gave_up = repo.mark_failed(sync, self._source, self._job, failures)
                if delta is not None:
                    # the totals are added with the rows they count: a kill between the two
                    # would otherwise leave settled files out of a resumed run's counts. The add is
                    # SQL on the stored cursor, so settlements that overlap lose nothing.
                    jobs_repo.checkpoint_add(sync, self._job, self._token, delta)
                return gave_up

            return await session.run_sync(write)

    async def stored_unsettled(
        self, image_ids: Sequence[str], run_tag: str
    ) -> Mapping[str, OwnPhoto]:
        async with self._session() as session:
            space = await get_primary_space(session, self._project, Target.ITEM)
            if space is None:  # ingest refuses such a project, so a photo of it cannot be stored
                raise ValueError(f'project {self._project} has no primary item space')
            found = await session.run_sync(
                lambda sync: repo.stored_by_run_unsettled(
                    sync,
                    self._source,
                    self._project,
                    run_tag,
                    image_ids,
                    vector_table=space.vector_table,
                    space_id=space.id,
                )
            )
        return {image: OwnPhoto(*stored) for image, stored in found.items()}

    async def waiting(self) -> RetryWait | None:
        async with self._session() as session:
            found = await session.run_sync(lambda sync: repo.waiting(sync, self._source))
        return None if found is None else RetryWait(*found)

    async def release(self) -> None:
        async with self._session() as session:
            await session.run_sync(lambda sync: repo.release_claims(sync, self._source, self._job))
