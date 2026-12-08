"""Every worker that consumes a queue whose jobs open the ``op_vector`` role holds that role's password.

``new_vector_async_engine`` opens the role (``CREATE TABLE`` and ``CREATE INDEX CONCURRENTLY`` of a
space's vector table, ``src/services/embedding_spaces/ddl.py`` and ``src/services/vector_index/build.py``).
A job kind reaches it when the task module that registers the kind imports, directly or through other
``src`` modules, one of those two. The job kind's queue (``src/config/job_kinds``) names the workers that
run it, by the ``-Q`` of their command. A new target of ``library_send`` builds a project and so its
vector tables: the install of 24 November failed that job with ``OP_DB_VECTOR_PASSWORD_FILE: the
password file /run/secrets/op_pg/vector_password cannot be read``, because only ``jobs-worker`` held it.

The exact set of roles per service (least privilege) is ``test_db_secret_mounts.py``; this test only
derives the services that must have ``vector`` from the code. Read from the YAML and the source alone,
for the deploy compose and the live harness.
"""

from __future__ import annotations

import ast
import re
from collections import deque
from functools import cache
from typing import TYPE_CHECKING, Any

import pytest

from src.config.job_kinds import KINDS
from tests.compose._helpers import REPO_ROOT, _load_yaml
from tests.compose.test_db_secret_mounts import _mounted_roles, _variable_roles


if TYPE_CHECKING:
    from pathlib import Path

FILES = ('docker-compose.yml', 'docker/test/compose.yml')
ENGINE_FACTORY = 'new_vector_async_engine'


def _module_of(name: str) -> str | None:
    """The module a dotted name lives in: itself, or the module that defines the imported name."""
    while name.startswith('src.'):
        if _module_file(name):
            return name
        name = name.rpartition('.')[0]
    return None


def _module_file(module: str) -> Path | None:
    base = REPO_ROOT / module.replace('.', '/')
    if base.with_suffix('.py').exists():
        return base.with_suffix('.py')
    return base / '__init__.py' if (base / '__init__.py').exists() else None


def _guarded(tree: ast.AST) -> set[int]:
    """The ids of the nodes under an ``if TYPE_CHECKING`` guard."""
    return {
        id(node)
        for guard in ast.walk(tree)
        if isinstance(guard, ast.If) and 'TYPE_CHECKING' in ast.unparse(guard.test)
        for node in ast.walk(guard)
    }


def _bindings(node: ast.AST) -> dict[str, str]:
    """``{local name: src module}`` of the import statements under ``node``, without type-only ones."""
    skipped = _guarded(node)
    pairs: list[tuple[str, str]] = []
    for stmt in ast.walk(node):
        if id(stmt) in skipped:
            continue
        if isinstance(stmt, ast.Import):
            pairs += [(a.asname or a.name.split('.')[0], a.name) for a in stmt.names]
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            pairs += [(a.asname or a.name, f'{stmt.module}.{a.name}') for a in stmt.names]
            pairs.append((stmt.module, stmt.module))
    return {local: name for local, name in pairs if name.startswith('src.')}


@cache
def _imports(path: Path) -> set[str]:
    """The ``src`` modules a file imports at any depth, but not those only under ``TYPE_CHECKING``."""
    bound = _bindings(ast.parse(path.read_text(encoding='utf-8')))
    return {module for name in bound.values() if (module := _module_of(name))}


def _handler_imports(tree: ast.Module, handler: str) -> set[str]:
    """The ``src`` modules one job handler uses. A task module holds handlers of different queues,
    so a module-wide reading would charge each handler with the imports of the others: a handler
    defined here is charged with its own imports and the module-level imports of the names it
    mentions; one imported from elsewhere, with the module it comes from."""
    top = _bindings(
        ast.Module(
            body=[n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)],
            type_ignores=[],
        )
    )
    function = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == handler
        ),
        None,
    )
    if function is None:
        found = {top[handler]} if handler in top else set(top.values())
    else:
        mentioned = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        found = {*_bindings(function).values(), *(top[m] for m in mentioned if m in top)}
    return {module for name in found if (module := _module_of(name))}


@cache
def _vector_modules() -> set[str]:
    """The modules that open the role: every ``src`` file that calls the engine factory."""
    opened = set()
    for source in (REPO_ROOT / 'src').rglob('*.py'):
        if source.name == 'engine.py' and source.parent.name == 'db':
            continue
        if re.search(rf'\b{ENGINE_FACTORY}\(', source.read_text(encoding='utf-8')):
            opened.add(source.relative_to(REPO_ROOT).with_suffix('').as_posix().replace('/', '.'))
    return opened


def _reaches(starts: set[str], targets: set[str]) -> bool:
    seen, queue = set(starts), deque(starts)
    while queue:
        module = queue.popleft()
        if module in targets:
            return True
        path = _module_file(module)
        for name in _imports(path) if path else ():
            if name not in seen:
                seen.add(name)
                queue.append(name)
    return False


def _registered(path: Path) -> list[tuple[str, str]]:
    """``(job kind, handler function name)`` of each ``register_job`` call of a task module."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return [
        (str(node.args[0].value), ast.unparse(node.args[1]))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == 'register_job'
        and len(node.args) > 1
        and isinstance(node.args[0], ast.Constant)
    ]


@cache
def _vector_queues() -> dict[str, str]:
    """``{queue: a job kind of it that opens the role}``."""
    targets = _vector_modules()
    queues: dict[str, str] = {}
    for task in sorted((REPO_ROOT / 'src/tasks').glob('*.py')):
        tree = ast.parse(task.read_text(encoding='utf-8'))
        for kind, handler in _registered(task):
            if _reaches(_handler_imports(tree, handler), targets):
                queues.setdefault(str(KINDS[kind].queue), kind)
    return queues


def _worker_queues(service: dict[str, Any]) -> set[str]:
    command = service.get('command')
    text = command if isinstance(command, str) else ' '.join(str(c) for c in command or [])
    match = re.search(r'celery -A src\.tasks\.app worker .*?-Q (\S+)', text)
    return set(match.group(1).split(',')) if match else set()


def test_the_vector_modules_are_the_two_that_build_tables_and_indexes() -> None:
    assert _vector_modules() == {
        'src.services.embedding_spaces.ddl',
        'src.services.vector_index.build',
    }


def test_the_library_send_job_is_one_that_opens_the_vector_role() -> None:
    queues = _vector_queues()
    assert queues['library'] == 'library_send'
    assert 'jobs' in queues


@pytest.mark.parametrize('path', FILES)
def test_every_worker_of_a_queue_that_opens_the_vector_role_holds_its_password(path: str) -> None:
    services = _load_yaml(REPO_ROOT / path)['services']
    needed = set(_vector_queues())
    consumers = {n: s for n, s in services.items() if _worker_queues(s) & needed}
    assert {'jobs-worker', 'library-worker'} <= set(consumers)
    problems = [
        f'{name}: mounts {"vector" in _mounted_roles(s)}, sets {"vector" in _variable_roles(s)}'
        for name, s in consumers.items()
        if 'vector' not in _mounted_roles(s) or 'vector' not in _variable_roles(s)
    ]
    assert not problems, f'{path}: a vector-role worker lacks the mount or the variable: {problems}'


def test_the_built_image_overlay_keeps_the_vector_mount_of_those_workers() -> None:
    """``compose.built.yml`` replaces the volumes (``!override``) of the services it lists, so a
    vector-role worker it lists must name the mount again."""
    built = _load_yaml(REPO_ROOT / 'docker/test/compose.built.yml')['services']
    base = _load_yaml(REPO_ROOT / 'docker/test/compose.yml')['services']
    needed = set(_vector_queues())
    lost = sorted(
        name
        for name, service in built.items()
        if _worker_queues(base.get(name, {})) & needed
        and not any(
            str(v).endswith(':/run/secrets/op_pg/vector_password:ro')
            for v in service.get('volumes') or []
        )
    )
    assert not lost, f'compose.built.yml drops the op_vector mount of {lost}'
