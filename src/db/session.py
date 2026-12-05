"""Scoped transactions: the only way application code reaches a row-level-secured table.

Every project-scoped table has row-level security keyed on transaction-local settings: ``op.scope`` and
``op.project_id`` (which rows), ``op.actor_kind`` and ``op.user_key`` (as whom). Only the database function
``op_bind_scope`` sets them, after it checks the actor: a person must be active and, for a project, a member;
the system binds any scope; no actor binds nothing (``actor_not_set``). The scope and the actor live in
context variables and are re-applied by a session ``after_begin`` event, so a scoped session that commits and
auto-begins again inside the same block keeps its binding instead of silently losing it. The settings are
transaction-local (``set_config(..., is_local => true)``, PostgreSQL 18 "Configuration Settings Functions"), so a
pooled connection never carries a binding to the next request. A session that opens a transaction outside any
helper has no scope and PostgreSQL raises ``scope_not_set`` on the first protected statement.

The actor: a person through :func:`bind_user_actor` (the request's principal, a job's starter; it narrows and
needs no permission), the system through :func:`system_actor` (only the modules of
``SYSTEM_ACTOR_MODULES``), a share through :func:`share_actor` (an album shared with a person, a link visitor's
session or a partner share; it narrows too, because ``op_bind_scope`` binds it only while the share is live
and raises ``share_not_live`` otherwise). ``deployment_tx`` sees every project's rows and is restricted to the
modules in ``src.db.scope_allowlist``.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
)
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from sqlalchemy import event, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import Session, sessionmaker

from src.db.engine import current_async_engine, get_sync_engine
from src.db.scope_allowlist import (
    DEPLOYMENT_TX_MODULES,
    PROCESS_ACTOR_MODULES,
    REBIND_PROJECT_MODULES,
    SYSTEM_ACTOR_MODULES,
)
from src.domain.wire_ids import parse_dashed, to_dashed


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from types import FrameType

    from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)

_TESTS_ROOT = Path(__file__).resolve().parents[2] / 'tests'
# One call per transaction begin; the function is SECURITY DEFINER and owned by the owner role, so it reads
# ``users`` and ``project_members`` past their policies (migration 0036, ``schema_0036/functions.py``).
_APPLY_SCOPE = text(
    'SELECT op_bind_scope(CAST(:scope AS text), CAST(:pid AS uuid), '
    'CAST(:actor_kind AS text), CAST(:user_key AS bigint), CAST(:share_ref AS text))'
)
# SQLSTATE 42501 ``insufficient_privilege`` with one of these messages is the binding's refusal.
_INSUFFICIENT_PRIVILEGE = '42501'
ACTOR_REFUSALS: frozenset[str] = frozenset({'not_a_member', 'user_not_active', 'actor_not_set'})
SHARE_NOT_LIVE = 'share_not_live'
"""The refusal of a share actor: the share is revoked, expired, not granted to the person, or its library's
owner is not active (``0038_sharing``). A request answers it with the one 404 ``share_not_found``."""


class ScopeNotAllowedError(PermissionError):
    """A module opened a transaction scope it is not listed for."""


class ScopeError(RuntimeError):
    """A scoped transaction was opened where it cannot be."""


@dataclass(frozen=True)
class Scope:
    kind: str
    project_id: str = ''


@dataclass(frozen=True)
class Actor:
    """Who a transaction acts as: a person (``user_key``), the system (``reason`` says why) or a share
    (``share_ref`` is ``album:<key>``, ``link:<session key>`` or ``partner:<key>``; an album or partner share
    also names the person)."""

    kind: Literal['user', 'system', 'share']
    user_key: int | None = None
    reason: str = ''
    share_ref: str | None = None


_scope: contextvars.ContextVar[Scope | None] = contextvars.ContextVar('op_db_scope', default=None)
_actor: contextvars.ContextVar[Actor | None] = contextvars.ContextVar('op_db_actor', default=None)


@dataclass
class _ProcessActor:
    """A script's actor: a context variable does not follow a script into the threads it starts, so a
    script binds the system for its whole process (``bind_script_actor``). The API and the workers never
    set it."""

    actor: Actor | None = None


_PROCESS = _ProcessActor()


def current_actor() -> Actor | None:
    """The actor the next transaction begin binds: the context's, else a script's process actor, else
    ``None`` (the database then refuses the bind)."""
    return _actor.get() or _PROCESS.actor


def bind_process_system_actor(reason: str) -> Actor:
    """Act as the system for the rest of this process, wherever no context actor is bound. Only for a
    script (``src.db.scope_allowlist.PROCESS_ACTOR_MODULES``)."""
    _require(PROCESS_ACTOR_MODULES, 'bind_process_system_actor')
    if not reason.strip():
        raise ScopeError('a script actor needs a reason')
    _PROCESS.actor = Actor('system', None, reason)
    logger.debug('process_actor reason=%s', reason)
    return _PROCESS.actor


def _bind_params(scope: Scope) -> dict[str, object]:
    actor = current_actor()
    return {
        'scope': scope.kind,
        'pid': scope.project_id or None,
        'actor_kind': None if actor is None else actor.kind,
        'user_key': None if actor is None else actor.user_key,
        'share_ref': None if actor is None else actor.share_ref,
    }


def _reapply_scope(_session: Session, _transaction: object, connection: Connection) -> None:
    scope = _scope.get()
    if scope is not None:
        connection.execute(_APPLY_SCOPE, _bind_params(scope))


event.listen(Session, 'after_begin', _reapply_scope)


def _caller_is_allowed(frame: FrameType, allowed: tuple[str, ...]) -> bool:
    module = frame.f_globals.get('__name__', '')
    spec = frame.f_globals.get('__spec__')
    if module == '__main__' and spec is not None:
        module = spec.name  # ``python -m pkg.mod`` keeps the import name only on the spec
    if any(fnmatchcase(module, p) or module.startswith(p + '.') for p in allowed):
        return True
    try:
        return Path(frame.f_code.co_filename).resolve().is_relative_to(_TESTS_ROOT)
    except OSError:
        return False


def _require(allowed: tuple[str, ...], helper: str) -> None:
    """Refuse unless the module that called ``helper`` (two frames up) is allowed."""
    caller = sys._getframe(2)  # the importer of the helper is the subject
    if not _caller_is_allowed(caller, allowed):
        msg = (
            f'{caller.f_globals.get("__name__", "?")} may not use {helper}; '
            'add it to src/db/scope_allowlist.py with its reason'
        )
        raise ScopeNotAllowedError(msg)


@contextmanager
def _acting_as(actor: Actor) -> Iterator[Actor]:
    token = _actor.set(actor)
    try:
        yield actor
    finally:
        _actor.reset(token)


def bind_user_actor(user_key: int) -> AbstractContextManager[Actor]:
    """Act as the person ``user_key`` for the block: every transaction that begins inside it (and every
    task started inside it, which copies the context) binds that person, and the database refuses a
    project the person is not an active member of. Narrows, so it needs no allow-list entry."""
    if isinstance(user_key, bool) or not isinstance(user_key, int) or user_key <= 0:
        msg = f'not a user key: {user_key!r}'
        raise ScopeError(msg)
    return _acting_as(Actor('user', user_key))


ShareKind = Literal['album', 'link', 'partner']
_PERSON_SHARES: frozenset[str] = frozenset({'album', 'partner'})


def share_actor(
    kind: ShareKind, ref: int, user_key: int | None = None
) -> AbstractContextManager[Actor]:
    """Act as a share for the block: ``album`` (``ref`` the album share's key, ``user_key`` the person it is
    shared with), ``partner`` (the partner share's key and the partner) or ``link`` (``ref`` the visitor
    session's key, no person). Every transaction that begins inside binds that share, and
    ``op_bind_scope`` refuses it (``share_not_live``) unless it is live at that moment. Narrows, so it needs
    no allow-list entry: a share binds only the library it belongs to, and only while it is granted."""
    if isinstance(ref, bool) or not isinstance(ref, int) or ref <= 0:
        msg = f'not a share key: {ref!r}'
        raise ScopeError(msg)
    if kind not in _PERSON_SHARES and kind != 'link':
        msg = f'not a kind of share: {kind!r}'
        raise ScopeError(msg)
    if (kind == 'link') != (user_key is None):
        msg = 'a link visitor is no person, and an album or partner share needs one'
        raise ScopeError(msg)
    if user_key is not None and (isinstance(user_key, bool) or user_key <= 0):
        msg = f'not a user key: {user_key!r}'
        raise ScopeError(msg)
    return _acting_as(Actor('share', user_key, share_ref=f'{kind}:{ref}'))


def system_actor(reason: str) -> AbstractContextManager[Actor]:
    """Act as the system for the block (work no person started: startup, ticks, a job's claim, a credential
    lookup). Allowed only to the modules in ``src.db.scope_allowlist.SYSTEM_ACTOR_MODULES``."""
    _require(SYSTEM_ACTOR_MODULES, 'system_actor')
    if not reason.strip():
        raise ScopeError('system_actor needs a reason')
    logger.debug('system_actor reason=%s', reason)
    return _acting_as(Actor('system', None, reason))


def _binding_refusal(exc: BaseException) -> str | None:
    """The first line of the message of an SQLSTATE 42501 error from a database call, else ``None``."""
    orig = exc.orig if isinstance(exc, DBAPIError) else None
    if getattr(orig, 'sqlstate', None) != _INSUFFICIENT_PRIVILEGE:
        return None
    diag = getattr(orig, 'diag', None)
    message = getattr(diag, 'message_primary', None) or str(orig)
    return message.strip().splitlines()[0].strip() if message.strip() else ''


def actor_refusal(exc: BaseException) -> str | None:
    """``not_a_member``, ``user_not_active`` or ``actor_not_set`` when ``exc`` is ``op_bind_scope``'s
    refusal (SQLSTATE 42501 with that message), else ``None``."""
    first = _binding_refusal(exc)
    return first if first in ACTOR_REFUSALS else None


def is_share_not_live(exc: BaseException) -> bool:
    """Whether ``exc`` is ``op_bind_scope`` refusing a share actor (``share_not_live``, SQLSTATE 42501)."""
    return _binding_refusal(exc) == SHARE_NOT_LIVE


def _project_id(project: uuid.UUID | str) -> str:
    parsed = parse_dashed(str(project))
    if parsed is None:
        msg = f'not a project id: {project!r}'
        raise ScopeError(msg)
    return to_dashed(parsed)


@asynccontextmanager
async def _scoped(session: AsyncSession, scope: Scope) -> AsyncIterator[AsyncSession]:
    """Bind ``scope`` for the block and commit on a clean exit, roll back on any error.

    The block may commit itself; the next statement auto-begins and ``after_begin`` re-applies
    the scope. A failure of the final commit propagates, so a write is never reported as done
    when it was not stored.
    """
    if session.in_transaction():
        msg = 'a scoped transaction needs a session with no transaction in progress'
        raise ScopeError(msg)
    token = _scope.set(scope)
    try:
        yield session
        if session.in_transaction():
            await session.commit()
    except BaseException:
        if session.in_transaction():
            await session.rollback()
        raise
    finally:
        _scope.reset(token)


@contextmanager
def _scoped_sync(session: Session, scope: Scope) -> Iterator[Session]:
    if session.in_transaction():
        msg = 'a scoped transaction needs a session with no transaction in progress'
        raise ScopeError(msg)
    token = _scope.set(scope)
    try:
        yield session
        if session.in_transaction():
            session.commit()
    except BaseException:
        if session.in_transaction():
            session.rollback()
        raise
    finally:
        _scope.reset(token)


def project_tx(
    session: AsyncSession, project: uuid.UUID | str
) -> AbstractAsyncContextManager[AsyncSession]:
    """A transaction that sees only ``project``'s rows; commits on exit, rolls back on error."""
    return _scoped(session, Scope('project', _project_id(project)))


@asynccontextmanager
async def _rebound(session: AsyncSession, scope: Scope) -> AsyncIterator[AsyncSession]:
    outer = _scope.get()
    if outer is None or outer.kind != 'project' or not session.in_transaction():
        msg = 'a rebound project needs a session inside a project transaction'
        raise ScopeError(msg)
    token = _scope.set(scope)
    try:
        await session.execute(_APPLY_SCOPE, _bind_params(scope))
        yield session
    finally:
        _scope.reset(token)
    # clean exit only: after an error the caller's transaction rolls back and the binding with it
    await session.execute(_APPLY_SCOPE, _bind_params(outer))


def rebound_project(
    session: AsyncSession, project: uuid.UUID | str
) -> AbstractAsyncContextManager[AsyncSession]:
    """Inside the open ``project_tx`` transaction, bind another project for a block, then bind the
    first one again: for the one row a job's transaction writes that a policy keys on another
    project (a send's ``combine_runs`` row names its target, its job names the library). The rows
    still go through row-level security, under that project's binding and the same actor, so a person
    who is not a member of the other project is refused there (``not_a_member``). Allowed only to the
    modules in ``src.db.scope_allowlist.REBIND_PROJECT_MODULES``."""
    _require(REBIND_PROJECT_MODULES, 'rebound_project')
    return _rebound(session, Scope('project', _project_id(project)))


def sync_project_tx(session: Session, project: uuid.UUID | str) -> AbstractContextManager[Session]:
    return _scoped_sync(session, Scope('project', _project_id(project)))


def deployment_tx(session: AsyncSession, reason: str) -> AbstractAsyncContextManager[AsyncSession]:
    """A transaction over every project's rows. Allowed only to the modules in the allowlist."""
    _require(DEPLOYMENT_TX_MODULES, 'deployment_tx')
    if not reason.strip():
        raise ScopeError('deployment_tx needs a reason')
    logger.debug('deployment_scope reason=%s', reason)
    return _scoped(session, Scope('deployment'))


def sync_deployment_tx(session: Session, reason: str) -> AbstractContextManager[Session]:
    _require(DEPLOYMENT_TX_MODULES, 'sync_deployment_tx')
    if not reason.strip():
        raise ScopeError('deployment_tx needs a reason')
    logger.debug('deployment_scope reason=%s', reason)
    return _scoped_sync(session, Scope('deployment'))


def async_session_factory() -> async_sessionmaker[AsyncSession]:
    """Sessions over the engine bound to this context, else the API engine.
    ``expire_on_commit=False`` so an attribute read after commit never does implicit I/O."""
    return async_sessionmaker(current_async_engine(), expire_on_commit=False)


def sync_session_factory() -> sessionmaker[Session]:
    """Sessions over the child's sync engine."""
    return sessionmaker(get_sync_engine(), expire_on_commit=False)


type OpenSession = Callable[[], AbstractAsyncContextManager[AsyncSession]]
"""Opens one session inside a scope the caller already chose (``JobContext.session``, a script's
``project_tx``): a service that must not hold a session across inference or a long computation takes
this and opens one per read or write."""


def project_sessions(project: uuid.UUID | str) -> OpenSession:
    """An :data:`OpenSession` of ``project``'s scope on the engine bound to this context: each call
    opens a session and a ``project_tx`` that commits when the block ends (a script's seam to the
    services that take an ``OpenSession``)."""

    @asynccontextmanager
    async def open_session() -> AsyncIterator[AsyncSession]:
        async with async_session_factory()() as session, project_tx(session, project):
            yield session

    return open_session


__all__ = [
    'ACTOR_REFUSALS',
    'SHARE_NOT_LIVE',
    'Actor',
    'OpenSession',
    'Scope',
    'ScopeError',
    'ScopeNotAllowedError',
    'actor_refusal',
    'async_session_factory',
    'bind_process_system_actor',
    'bind_user_actor',
    'current_actor',
    'deployment_tx',
    'is_share_not_live',
    'project_sessions',
    'project_tx',
    'share_actor',
    'sync_deployment_tx',
    'sync_project_tx',
    'sync_session_factory',
    'system_actor',
]
