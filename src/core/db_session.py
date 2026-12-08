"""HTTP face of the database layer: the request session and how a database failure reaches the client.

``DbSessionDep`` opens one session per request and closes it. It is declared with
``scope="function"``: FastAPI otherwise runs a ``yield`` dependency's exit code after the
response has been sent, when a failure can no longer change the status
(https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/#early-exit-and-scope).
The dependency never commits. Every write commits inside ``project_tx`` or ``deployment_tx``
in the service, before the handler returns, so a failed commit is a 5xx and never a 2xx. SSE and
other streaming routes never declare it: a session held for the life of a stream would pin a
pooled connection.

A request that cannot get a connection in time, or waits on a lock past the role's ``lock_timeout``,
is told to retry (503 ``database_busy`` with ``Retry-After``); a request that cannot reach the database at all gets 503
``database_unavailable``. Neither is a 500, and neither is retried in-process. A request that needs a role
whose password file this service does not hold gets 503 ``database_role_unavailable`` naming the variable
(an operator fixes the deployment; a retry does not help, so there is no ``Retry-After``).

The database refuses to bind a transaction to a project for a person who is not an active member of it
(``op_bind_scope``, SQLSTATE 42501 ``not_a_member`` or ``user_not_active``): 404 ``project_not_found``, the
answer a project that does not exist gets, so a refusal never tells that the project exists. A bind with no
actor (``actor_not_set``) is a server bug: 500 ``internal_isolation_error``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import psycopg
from fastapi import Depends
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError, ProgrammingError, TimeoutError as PoolTimeoutError
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.database import DatabaseConfigError
from src.core.logging import get_logger, get_request_id
from src.core.request_path import logged_path
from src.db.session import actor_refusal, async_session_factory, is_share_not_live
from src.domain.share_words import SHARE_NOT_FOUND_WORDS
from src.schemas.curation.config_common import error_body


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi import FastAPI, Request

logger = get_logger(__name__)


async def get_db() -> AsyncIterator[AsyncSession]:
    async with async_session_factory()() as session:
        yield session


DbSessionDep = Annotated[AsyncSession, Depends(get_db, scope='function')]

DATABASE_BUSY_RETRY_AFTER_SECONDS = 2
DATABASE_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
# PostgreSQL errcodes appendix, class 55: lock_not_available (``lock_timeout`` and ``NOWAIT``).
_LOCK_NOT_AVAILABLE = '55P03'


def _unavailable(code: str, detail: str, retry_after: int) -> JSONResponse:
    req_id = get_request_id()
    return JSONResponse(
        status_code=503,
        content={'detail': detail, 'code': code, 'request_id': req_id},
        headers={'Retry-After': str(retry_after), 'X-Request-ID': req_id},
    )


async def database_busy_response(request: Request, exc: PoolTimeoutError) -> JSONResponse:
    """The request pool had no free connection within its wait."""
    logger.warning('database_busy', path=logged_path(request), error=str(exc))
    return _unavailable(
        'database_busy',
        'The database is busy; retry shortly',
        DATABASE_BUSY_RETRY_AFTER_SECONDS,
    )


async def database_unavailable_response(request: Request, exc: OperationalError) -> JSONResponse:
    """The connection itself failed (refused, reset, host down), or a lock wait ran out.

    A lock wait that hits the role's ``lock_timeout`` (SQLSTATE 55P03 ``lock_not_available``,
    ``psycopg.errors.LockNotAvailable``) is overload like a pool wait: 503 ``database_busy``.
    Any other server-side error, such as a cancelled statement, is a subclass of the driver's
    ``OperationalError`` and stays a 500: only the bare class and the connect timeout (a stalled
    connect, bounded by ``CONNECT_TIMEOUT_S``) mean no usable connection.
    """
    if getattr(exc.orig, 'sqlstate', None) == _LOCK_NOT_AVAILABLE:
        logger.warning('database_busy', path=logged_path(request), error=str(exc.orig))
        return _unavailable(
            'database_busy',
            'The database is busy; retry shortly',
            DATABASE_BUSY_RETRY_AFTER_SECONDS,
        )
    if type(exc.orig) not in (psycopg.OperationalError, psycopg.errors.ConnectionTimeout):
        raise exc
    logger.error('database_unavailable', path=logged_path(request), error=str(exc.orig))
    return _unavailable(
        'database_unavailable',
        'The database is unavailable; retry shortly',
        DATABASE_UNAVAILABLE_RETRY_AFTER_SECONDS,
    )


async def database_role_unavailable_response(
    request: Request, exc: DatabaseConfigError
) -> JSONResponse:
    """A database role's setting or password file cannot be used by this process: 503 with the
    variable's name (never the file path), not a bare 500."""
    req_id = get_request_id()
    logger.error('database_role_unavailable', path=logged_path(request), error=str(exc))
    return JSONResponse(
        status_code=503,
        content={
            'detail': f'A database role this request needs is not available here ({exc.name})',
            'code': 'database_role_unavailable',
            'request_id': req_id,
        },
        headers={'X-Request-ID': req_id},
    )


async def actor_refused_response(request: Request, exc: ProgrammingError) -> JSONResponse:
    """The database refused the actor of the request's transaction (``op_bind_scope``)."""
    if is_share_not_live(exc):
        # a share revoked between the guard and a later transaction of the same request
        logger.info('share_refused path=%s reason=not_live', logged_path(request))
        return JSONResponse(
            status_code=404,
            content={'detail': error_body('share_not_found', SHARE_NOT_FOUND_WORDS)},
        )
    refusal = actor_refusal(exc)
    if refusal is None:
        raise exc
    if refusal == 'actor_not_set':
        logger.error('internal_isolation_error', path=logged_path(request), error=refusal)
        body = error_body(
            'internal_isolation_error', 'The request was refused to keep projects isolated.'
        )
        return JSONResponse(status_code=500, content={'detail': body})
    logger.info('project_refused', path=logged_path(request), reason=refusal)
    return JSONResponse(
        status_code=404, content={'detail': error_body('project_not_found', 'no such project')}
    )


def install_database_error_handlers(application: FastAPI) -> None:
    application.exception_handler(DatabaseConfigError)(database_role_unavailable_response)
    application.exception_handler(PoolTimeoutError)(database_busy_response)
    application.exception_handler(OperationalError)(database_unavailable_response)
    application.exception_handler(ProgrammingError)(actor_refused_response)


__all__ = ['DbSessionDep', 'get_db', 'install_database_error_handlers']
