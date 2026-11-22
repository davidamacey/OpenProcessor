"""Every service that opens a database role mounts that role's password file and sets its variable,
and no other service does (least privilege).

``SERVICE_ROLES`` is the map from a service to the roles its code reads; ``READERS`` is the map from
a role to the source files that read it. The second is checked against the code, so a new reader
of a role forces both maps (and the compose files) to be revisited. Why each service needs its
roles: the vector DDL (``project_create``, the re-index build) runs only in the ``jobs`` queue
consumer; ``db_backup`` (owner) runs only in the ``periodic`` consumer; nothing else opens
``owner``, ``super`` or ``vector`` outside ``db-migrate``.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml


SECRET_DIR = '/run/secrets/op_pg'
ALL_ROLES = {'app', 'owner', 'super', 'vector'}

APP_ONLY_PROD = (
    'api-py',
    'interactive-worker',
    'open-vocab-worker',
    'cluster-worker',
    'jobs-beat',
    'model-export-worker',
    'curation-detection-worker',
    'curation-vlm-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
    'curation-evaluator',
    'curation-trainer',
)
APP_ONLY_HARNESS = (
    'api',
    'interactive-worker',
    'periodic-worker',
    'jobs-beat',
    'assist-loop-worker',
    'cluster-worker',
    'trainer',
    'open-vocab-worker',
    'autolabel-worker',
    'export-worker',
    'detection-worker',
    'eval-worker',
    'arbiter-worker',
)

SERVICE_ROLES: dict[str, dict[str, set[str]]] = {
    'docker-compose.yml': {
        **{name: {'app'} for name in APP_ONLY_PROD},
        'jobs-worker': {'app', 'vector'},
        'periodic-worker': {'app', 'owner'},
        'db-migrate': set(ALL_ROLES),
    },
    'docker/test/compose.yml': {
        **{name: {'app'} for name in APP_ONLY_HARNESS},
        'jobs-worker': {'app', 'vector'},
        'db-migrate': set(ALL_ROLES),
    },
}

# Services that hold a database secret for a reason other than an app role: the image's own
# POSTGRES_PASSWORD_FILE.
OTHER_HOLDERS = {'postgres'}

READERS: dict[str, set[str]] = {
    'vector': {'src/db/engine.py'},
    'owner': {'scripts/db/migrate.py', 'src/db/roles.py', 'src/services/periodic/db_backup.py'},
    'super': {'scripts/db/migrate.py'},
}


def _env(service: dict[str, Any]) -> dict[str, str]:
    env = service.get('environment') or {}
    if isinstance(env, list):
        return dict(item.split('=', 1) for item in env if '=' in item)
    return {k: str(v) for k, v in env.items()}


def _mounted_roles(service: dict[str, Any]) -> set[str]:
    roles: set[str] = set()
    for volume in service.get('volumes') or []:
        if not isinstance(volume, str):
            continue
        # The source may hold `${VAR:-default}`, so the target is found from the end.
        match = re.search(r':(/[^:]+)(?::(?:ro|rw))?$', volume)
        target = match.group(1) if match else ''
        if target == SECRET_DIR:
            roles |= ALL_ROLES
        elif target.startswith(f'{SECRET_DIR}/') and target.endswith('_password'):
            roles.add(target.rsplit('/', 1)[1].removesuffix('_password'))
    return roles


def _variable_roles(service: dict[str, Any]) -> set[str]:
    roles = set()
    for key in _env(service):
        found = re.fullmatch(r'OP_DB_([A-Z]+)_PASSWORD_FILE', key)
        if found:
            roles.add(found.group(1).lower())
    return roles


@pytest.mark.parametrize('path', sorted(SERVICE_ROLES))
def test_each_service_holds_exactly_the_roles_its_code_reads(path: str) -> None:
    services = _load_yaml(REPO_ROOT / path)['services']
    expected = SERVICE_ROLES[path]
    problems = []
    for name, service in services.items():
        if name in OTHER_HOLDERS:
            continue
        want = expected.get(name, set())
        mounted = _mounted_roles(service)
        if mounted != want:
            problems.append(f'{name}: mounts {sorted(mounted)}, wants {sorted(want)}')
        if _variable_roles(service) != want:
            problems.append(
                f'{name}: sets OP_DB_*_PASSWORD_FILE for {sorted(_variable_roles(service))},'
                f' wants {sorted(want)}'
            )
    missing = sorted(set(expected) - set(services))
    assert not missing, f'{path}: mapped services that do not exist: {missing}'
    assert not problems, f'{path}:\n' + '\n'.join(problems)


def test_the_role_readers_in_the_code_are_the_ones_the_map_assumes() -> None:
    found: dict[str, set[str]] = {role: set() for role in READERS}
    roots = ('src', 'scripts', 'export')
    for root in roots:
        for source in (REPO_ROOT / root).rglob('*.py'):
            text = source.read_text(encoding='utf-8')
            rel = source.relative_to(REPO_ROOT).as_posix()
            for role in ('owner', 'super'):
                if re.search(rf"\.password\(\s*'{role}'", text):
                    found[role].add(rel)
            if re.search(r"database_url\([^)]*'vector'", text):
                found['vector'].add(rel)
    assert found == READERS
    for role in ('app', 'owner', 'super', 'vector'):
        assert role in ALL_ROLES
