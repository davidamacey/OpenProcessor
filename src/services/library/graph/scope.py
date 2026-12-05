"""The transaction every statement of the graph build runs in, and what a cancelled statement becomes.

A stage reads and writes in chunks, one project transaction each. Each is opened here with a bound on every
statement (:data:`STATEMENT_TIMEOUT_S`): a chunk of a good plan takes well under a second and a whole build of the
largest library a few seconds, so a statement that is still running after three minutes has a bad plan, and the
build must free the library queue's worker (the one it holds) instead of holding it to the job's own limit. The
database default for a job connection is 30 minutes (``src.db.engine.JOB_STATEMENT_TIMEOUT``).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Final

import psycopg.errors
from sqlalchemy.exc import DBAPIError

from src.db.repos.statement_budget import bound_statements
from src.db.session import async_session_factory, project_tx
from src.domain.job_failure import JobFailedError


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

STATEMENT_TIMEOUT_S: Final = 180
"""The longest one statement of a graph build may run."""
QUERY_CANCELED: Final = 'query_canceled'
"""The ``error_code`` of a build that stopped because the database cancelled one of its statements."""


@asynccontextmanager
async def graph_tx(project: uuid.UUID) -> AsyncIterator[AsyncSession]:
    """A new session in a ``project_tx`` of ``project`` whose statements are bounded by :data:`STATEMENT_TIMEOUT_S`."""
    async with async_session_factory()() as session, project_tx(session, project):
        await bound_statements(session, STATEMENT_TIMEOUT_S)
        yield session


def canceled(error: BaseException) -> bool:
    """Whether ``error`` is the database cancelling a statement (the limit, or an administrator)."""
    return isinstance(error, DBAPIError) and isinstance(error.orig, psycopg.errors.QueryCanceled)


def cancelled_stage(stage: str) -> JobFailedError:
    """The failure of a build whose statement was cancelled in ``stage``: a stable code and words, and no statement
    text. Nothing is lost: a stage is idempotent, the next build runs it again."""
    return JobFailedError(
        QUERY_CANCELED,
        f'The database cancelled a statement of the {stage} stage (it ran over {STATEMENT_TIMEOUT_S} s, or an '
        'administrator stopped it). The stage starts again with the next build.',
    )
