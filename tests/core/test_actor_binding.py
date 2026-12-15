"""The actor of a scoped transaction, without a database: who may bind it, what the binding sends, and how
the database's refusal reaches a client.

Chapter 13 INTERFACE section 7: every transaction begin calls ``op_bind_scope(scope, project, actor kind,
user key)``; a person is bound by ``bind_user_actor`` (narrows, no permission), the system by
``system_actor`` (only the modules of ``SYSTEM_ACTOR_MODULES``). The database rules themselves are proven
as the application role in ``tests/db/test_bind_scope.py`` (``-m db``).
"""

from __future__ import annotations

import asyncio
import contextvars
import uuid
from typing import Any

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Connection
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from src.core.db_session import install_database_error_handlers
from src.db import session as session_mod
from src.db.session import (
    Actor,
    ScopeError,
    ScopeNotAllowedError,
    actor_refusal,
    bind_user_actor,
    current_actor,
    system_actor,
)
from tests._fake_args import fake_as


def _system_from(module_name: str, filename: str, reason: str = 'probe') -> Any:
    """Call ``system_actor(reason)`` from a frame whose module is ``module_name``."""
    code = compile('result = system_actor(reason)', filename, 'exec')
    namespace: dict[str, Any] = {
        '__name__': module_name,
        'system_actor': system_actor,
        'reason': reason,
    }
    exec(code, namespace)  # the test needs a caller frame with a chosen module name
    return namespace['result']


@pytest.fixture
def no_actor() -> Any:
    """Run the test body's checks with no actor bound (the suite binds the system by default)."""
    return contextvars.Context()


def test_nothing_is_bound_in_a_fresh_context(no_actor: contextvars.Context) -> None:
    assert no_actor.run(current_actor) is None


def test_a_person_is_bound_for_the_block_and_unbound_after(no_actor: contextvars.Context) -> None:
    def body() -> None:
        with bind_user_actor(42) as actor:
            assert actor == Actor('user', 42)
            assert current_actor() == Actor('user', 42)
        assert current_actor() is None

    no_actor.run(body)


@pytest.mark.parametrize('bad', [0, -1, True, '7', None, 1.0])
def test_a_person_needs_a_positive_integer_key(bad: object) -> None:
    with pytest.raises(ScopeError, match='user key'):
        bind_user_actor(fake_as(int, bad))


@pytest.mark.parametrize(
    ('module', 'filename'),
    [
        ('src.services.rogue', '/srv/app/src/services/rogue.py'),
        ('src.routers.curation.library', '/srv/app/src/routers/curation/library.py'),
        ('src.services.accounts.sessions', '/srv/app/src/services/accounts/sessions.py'),
        ('__main__', '/srv/app/scripts/curation/vlm_pending.py'),
    ],
)
def test_the_system_actor_is_refused_to_a_module_outside_the_list(
    module: str, filename: str
) -> None:
    with pytest.raises(ScopeNotAllowedError, match='may not use system_actor'):
        _system_from(module, filename)


@pytest.mark.parametrize(
    ('module', 'filename'),
    [
        ('src.app.lifespan', '/srv/app/src/app/lifespan.py'),
        ('src.tasks.runtime.job_task', '/srv/app/src/tasks/runtime/job_task.py'),
        ('src.tasks.periodic', '/srv/app/src/tasks/periodic.py'),
        ('src.services.periodic.runner', '/srv/app/src/services/periodic/runner.py'),
        ('src.services.accounts.credentials', '/srv/app/src/services/accounts/credentials.py'),
        ('src.services.accounts.admin', '/srv/app/src/services/accounts/admin.py'),
        (
            'src.services.projects.script_binding',
            '/srv/app/src/services/projects/script_binding.py',
        ),
    ],
)
def test_the_listed_modules_bind_the_system_with_their_reason(
    no_actor: contextvars.Context, module: str, filename: str
) -> None:
    def body() -> None:
        with _system_from(module, filename, 'tick') as actor:
            assert actor == Actor('system', None, 'tick')
            assert current_actor() == actor
        assert current_actor() is None

    no_actor.run(body)


def test_a_test_module_may_bind_the_system(no_actor: contextvars.Context) -> None:
    def body() -> None:
        with system_actor('a test') as actor:
            assert actor.kind == 'system'

    no_actor.run(body)


def test_the_system_actor_needs_a_reason() -> None:
    with pytest.raises(ScopeError, match='reason'):
        system_actor('  ')


def test_a_task_started_inside_the_block_keeps_the_actor(no_actor: contextvars.Context) -> None:
    async def main() -> Actor | None:
        with bind_user_actor(7):
            task = asyncio.get_running_loop().create_task(_read_actor_later())
        return await task

    assert no_actor.run(asyncio.run, main()) == Actor('user', 7)


async def _read_actor_later() -> Actor | None:
    await asyncio.sleep(0)
    return current_actor()


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, statement: Any, params: dict[str, Any]) -> None:
        self.calls.append((str(statement), params))


def _reapply(recorder: _Recorder) -> None:
    session_mod._reapply_scope(fake_as(Session, None), None, fake_as(Connection, recorder))


def _begin_under(scope: session_mod.Scope, actor_cm: Any) -> list[tuple[str, dict[str, Any]]]:
    recorder = _Recorder()

    def body() -> None:
        token = session_mod._scope.set(scope)
        try:
            if actor_cm is None:
                _reapply(recorder)
            else:
                with actor_cm():
                    _reapply(recorder)
        finally:
            session_mod._scope.reset(token)

    contextvars.Context().run(body)
    return recorder.calls


def test_a_begin_binds_the_project_with_the_person_through_op_bind_scope() -> None:
    pid = str(uuid.uuid4())
    [(sql, params)] = _begin_under(session_mod.Scope('project', pid), lambda: bind_user_actor(9))
    assert 'op_bind_scope(' in sql
    assert 'set_config' not in sql
    assert params == {
        'scope': 'project',
        'pid': pid,
        'actor_kind': 'user',
        'user_key': 9,
        'share_ref': None,
    }


def test_a_deployment_begin_sends_no_project_and_the_system() -> None:
    [(_sql, params)] = _begin_under(session_mod.Scope('deployment'), lambda: system_actor('test'))
    assert params == {
        'scope': 'deployment',
        'pid': None,
        'actor_kind': 'system',
        'user_key': None,
        'share_ref': None,
    }


def test_a_begin_with_no_actor_still_calls_the_binding_so_the_database_refuses_it() -> None:
    [(_sql, params)] = _begin_under(session_mod.Scope('project', str(uuid.uuid4())), None)
    assert params['actor_kind'] is None
    assert params['user_key'] is None


def test_a_begin_outside_any_scope_binds_nothing() -> None:
    recorder = _Recorder()
    contextvars.Context().run(_reapply, recorder)
    assert recorder.calls == []


def _db_error(message: str, cls: type[psycopg.Error] = psycopg.errors.InsufficientPrivilege) -> Any:
    return ProgrammingError('SELECT op_bind_scope(...)', {}, cls(message))


@pytest.mark.parametrize('code', ['not_a_member', 'user_not_active', 'actor_not_set'])
def test_the_three_binding_refusals_are_recognised(code: str) -> None:
    assert actor_refusal(_db_error(code)) == code


@pytest.mark.parametrize(
    'exc',
    [
        _db_error('scope_not_set'),
        _db_error('permission denied for table users'),
        _db_error('not_a_member', psycopg.errors.UndefinedTable),
        ValueError('not_a_member'),
    ],
)
def test_other_errors_are_not_binding_refusals(exc: Exception) -> None:
    assert actor_refusal(exc) is None


def _client(exc: Exception) -> TestClient:
    app = FastAPI()
    install_database_error_handlers(app)

    @app.get('/work')
    def work() -> None:
        raise exc

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize('code', ['not_a_member', 'user_not_active'])
def test_a_person_refused_by_the_binding_gets_404_project_not_found(code: str) -> None:
    response = _client(_db_error(code)).get('/work')
    assert response.status_code == 404
    assert response.json()['detail']['error'] == 'project_not_found'
    assert code not in response.text


def test_a_binding_with_no_actor_is_a_server_bug_500_internal_isolation_error() -> None:
    response = _client(_db_error('actor_not_set')).get('/work')
    assert response.status_code == 500
    assert response.json()['detail']['error'] == 'internal_isolation_error'


def test_any_other_insufficient_privilege_stays_a_plain_500() -> None:
    response = _client(_db_error('permission denied for table users')).get('/work')
    assert response.status_code == 500
    assert 'project_not_found' not in response.text
