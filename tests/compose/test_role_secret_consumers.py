"""Every worker whose jobs read a database role's password holds that role's password file.

The password files a service needs are derived from the code, not listed by hand: a source file reads a
role when it calls ``.password('<role>')``, a call into the connection layer as that role (``database_url(..., 'vector')``,
``one_off_connection('vector', ...)``, ``server_connection(...)``, ``server_engine(...)``) or the vector engine factory;
a job handler reaches it through the ``src`` modules it imports (the walk of ``test_vector_role_consumers``);
the job kind's queue names the workers (by the ``-Q`` of their command) that run it. The restore's prepare
runs the migrations in ``backup-worker`` (``dump_restore.restore_into`` -> ``roles.ensure_roles``), which
reads the ``op_vector`` password: the worker mounted three of the four files and no restore could finish
(chapter 11 gate, run 2, C11-3). The exact set per service (least privilege) is ``test_db_secret_mounts.py``.
"""

from __future__ import annotations

import re
from functools import cache

import pytest

from src.config.job_kinds import KINDS
from tests.compose._helpers import REPO_ROOT, _load_yaml
from tests.compose.test_db_secret_mounts import (
    _mounted_roles,
    _variable_roles,
    reads_through_the_connection_layer,
)
from tests.compose.test_vector_role_consumers import (
    ENGINE_FACTORY,
    FILES,
    _handler_imports,
    _reaches,
    _registered,
    _worker_queues,
)


ROLES = ('owner', 'super', 'vector')


def _reads(text: str, role: str) -> bool:
    if re.search(rf"\.password\(\s*'{role}'", text) or reads_through_the_connection_layer(
        text, role
    ):
        return True
    return role == 'vector' and re.search(rf'\b{ENGINE_FACTORY}\(', text) is not None


@cache
def _role_modules() -> dict[str, set[str]]:
    """``{role: the src modules that read its password}``."""
    found: dict[str, set[str]] = {role: set() for role in ROLES}
    for source in (REPO_ROOT / 'src').rglob('*.py'):
        if source.name == 'engine.py' and source.parent.name == 'db':
            continue  # defines the url builders and the engine factory; it reads no password itself
        text = source.read_text(encoding='utf-8')
        module = source.relative_to(REPO_ROOT).with_suffix('').as_posix().replace('/', '.')
        for role in ROLES:
            if _reads(text, role):
                found[role].add(module)
    return found


@cache
def _role_queues() -> dict[str, set[str]]:
    """``{role: the queues one of whose job kinds reaches a module that reads the role}``."""
    import ast

    modules = _role_modules()
    queues: dict[str, set[str]] = {role: set() for role in ROLES}
    for task in sorted((REPO_ROOT / 'src/tasks').glob('*.py')):
        tree = ast.parse(task.read_text(encoding='utf-8'))
        for kind, handler in _registered(task):
            start = _handler_imports(tree, handler)
            for role in ROLES:
                if _reaches(start, modules[role]):
                    queues[role].add(str(KINDS[kind].queue))
    return queues


def test_the_restores_migration_run_reaches_the_vector_password() -> None:
    assert 'src.db.roles' in _role_modules()['vector']
    assert 'backup' in _role_queues()['vector']


@pytest.mark.parametrize('path', FILES)
def test_every_worker_holds_the_password_files_its_jobs_read(path: str) -> None:
    services = _load_yaml(REPO_ROOT / path)['services']
    problems = []
    for role, queues in _role_queues().items():
        for name, service in services.items():
            if not _worker_queues(service) & queues:
                continue
            if role not in _mounted_roles(service) or role not in _variable_roles(service):
                problems.append(f'{name}: a job on its queue reads the {role} password')
    assert not problems, f'{path}: {problems}'
