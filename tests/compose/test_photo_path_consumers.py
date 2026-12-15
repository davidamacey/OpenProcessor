"""Every Celery worker of the Python app has the front's address, except one that never reaches it.

``get_photo_path_client()`` raises ``EnvError`` naming ``OP_PHOTO_PATH_URL`` when it is empty, so a
worker without it fails every task that reaches the client at run time. This list kept growing one
queue at a time (the ``library`` queue on 24 November, ``backup`` after it, then ``periodic`` at the
v0.7.0 acceptance run: ``op.periodic.share_sweep`` deletes expired share zips through the front).

The rule is now the other way round: every service that runs ``celery -A src.tasks.app worker`` gets
the variable, unless all of its queues are in ``NO_FRONT_QUEUES``. A queue is added there only while
the import closure of its task bodies provably does not reach ``src.clients.photo_path``; a second
test pins that, so the exemption cannot go stale. The closure is a sound over-approximation of what a
task can call (lazy imports count), which is the point: a task that might reach the client needs it.

Read from the YAML alone, for the deploy compose, the arbiter overlay and the harness. The home overlay
runs every worker of the app as a member of the combined ``api`` container (``docker/app/s6-rc.d``), so
there the container itself must carry the variable. The Helm chart sets it in the ``op.commonEnv`` block
that every worker pod includes.
"""

from __future__ import annotations

import ast
import re
from functools import cache
from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml


PHOTO_PATH_MODULE = 'src.clients.photo_path'
NO_FRONT_QUEUES = frozenset({'arbiter'})
"""Queues whose tasks never reach the client. ``arbiter`` runs ``op.periodic.gpu_arbiter`` only."""
NO_FRONT_ROOTS = {
    'arbiter': ('src.services.periodic.gpu_arbiter', 'src.services.periodic.gpu_arbiter_docker')
}
HOME_FILE = 'deploy/compose/docker-compose.home.yml'
FILES = (
    'docker-compose.yml',
    'deploy/compose/docker-compose.gpu-arbiter.yml',
    'docker/test/compose.yml',
)


def _queues(service: dict[str, Any]) -> set[str]:
    """The ``-Q`` queues of a service whose command is a Celery worker of the Python app."""
    command = service.get('command')
    text = command if isinstance(command, str) else ' '.join(str(c) for c in command or [])
    match = re.search(r'celery -A src\.tasks\.app worker .*?-Q (\S+)', text)
    return set(match.group(1).split(',')) if match else set()


def _env(service: dict[str, Any]) -> dict[str, str]:
    env = service.get('environment') or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(e.split('=', 1) for e in env if '=' in e)


def _module_file(module: str):
    base = REPO_ROOT.joinpath(*module.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.exists():
            return candidate
    return None


@cache
def _imports(module: str) -> frozenset[str]:
    """The ``src`` modules one module imports, at the top or inside a function."""
    path = _module_file(module)
    if path is None:
        return frozenset()
    package = module if path.name == '__init__.py' else module.rpartition('.')[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.')[: len(package.split('.')) - (node.level - 1)]
                base = '.'.join([*parts, *([node.module] if node.module else [])])
            found.add(base)
            found.update(f'{base}.{alias.name}' for alias in node.names)
    return frozenset(m for m in found if m.startswith('src.'))


def _closure(roots: tuple[str, ...]) -> set[str]:
    seen: set[str] = set()
    todo = list(roots)
    while todo:
        module = todo.pop()
        if module not in seen:
            seen.add(module)
            todo.extend(_imports(module))
    return seen


@pytest.mark.parametrize('path', FILES)
def test_every_worker_of_a_photo_path_queue_has_the_front_address(path: str) -> None:
    services = _load_yaml(REPO_ROOT / path)['services']
    workers = {n: _queues(s) for n, s in services.items() if _queues(s)}
    assert workers, f'{path}: no Celery worker of the Python app found'
    missing = sorted(
        n
        for n, queues in workers.items()
        if not queues <= NO_FRONT_QUEUES and not _env(services[n]).get('OP_PHOTO_PATH_URL')
    )
    assert not missing, f'{path}: no OP_PHOTO_PATH_URL on {missing}'


def test_the_combined_home_container_has_the_front_address() -> None:
    """Under the home layout the workers are s6 members of ``api`` and read its environment."""
    services = _load_yaml(REPO_ROOT / HOME_FILE)['services']
    assert _env(services['api']).get('OP_PHOTO_PATH_URL') == 'http://api:8001'


def test_deploy_compose_has_the_workers_that_matter() -> None:
    services = _load_yaml(REPO_ROOT / 'docker-compose.yml')['services']
    assert 'periodic' in _queues(services['periodic-worker'])
    assert 'library' in _queues(services['library-worker'])


@pytest.mark.parametrize('queue', sorted(NO_FRONT_QUEUES))
def test_a_queue_without_the_front_address_never_reaches_the_client(queue: str) -> None:
    assert PHOTO_PATH_MODULE not in _closure(NO_FRONT_ROOTS[queue])


def test_the_periodic_queue_reaches_the_client() -> None:
    """The share-zip sweep is the case that broke the v0.7.0 acceptance run."""
    assert PHOTO_PATH_MODULE in _closure(('src.services.periodic.share_sweep',))
