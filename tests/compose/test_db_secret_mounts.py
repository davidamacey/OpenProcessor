"""Every service that opens a database role mounts that role's password file and sets its variable,
and no other service does (least privilege).

``SERVICE_ROLES`` is the map from a service to the roles its code reads; ``READERS`` is the map from
a role to the source files that read it. The second is checked against the code, so a new reader
of a role forces both maps (and the compose files) to be revisited. Why each service needs its
roles: the vector DDL (``project_create``, the re-index build, the new target of a ``library_send``)
runs only in the ``jobs`` and ``library`` queue consumers; the library backup (``backup-worker``) holds ``owner`` for the dump and ``super`` for the
restore; nothing else opens ``owner``, ``super`` or ``vector`` outside ``db-migrate``.
"""

from __future__ import annotations

import re
import shutil
from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml, render


SECRET_DIR = '/run/secrets/op_pg'
ALL_ROLES = {'app', 'owner', 'super', 'vector'}

APP_ONLY_PROD = (
    'api-py',
    'interactive-worker',
    'open-vocab-worker',
    'cluster-worker',
    'media-remux-worker',
    'media-transcode-worker',
    'media-analyse-worker',
    'library-render',
    'jobs-beat',
    'model-export-worker',
    'curation-detection-worker',
    'curation-vlm-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
    'curation-evaluator',
    'curation-trainer',
    'curation-probe-worker',
)
APP_ONLY_HARNESS = (
    'api',
    'interactive-worker',
    'jobs-beat',
    'assist-loop-worker',
    'cluster-worker',
    'media-remux-worker',
    'media-transcode-worker',
    'media-analyse-worker',
    'library-render',
    'trainer',
    'open-vocab-worker',
    'autolabel-worker',
    'export-worker',
    'probe-worker',
    'detection-worker',
    'eval-worker',
    'arbiter-worker',
)

SERVICE_ROLES: dict[str, dict[str, set[str]]] = {
    'docker-compose.yml': {
        **{name: {'app'} for name in APP_ONLY_PROD},
        'jobs-worker': {'app', 'vector'},
        'library-worker': {'app', 'vector'},
        'periodic-worker': {'app'},
        'backup-worker': {'app', 'owner', 'super'},
        'db-migrate': set(ALL_ROLES),
    },
    'docker/test/compose.yml': {
        **{name: {'app'} for name in APP_ONLY_HARNESS},
        'jobs-worker': {'app', 'vector'},
        'library-worker': {'app', 'vector'},
        'periodic-worker': {'app'},
        'backup-worker': {'app', 'owner', 'super'},
        'db-migrate': set(ALL_ROLES),
    },
}

# Services that hold a database secret for a reason other than an app role: the image's own
# POSTGRES_PASSWORD_FILE.
OTHER_HOLDERS = {'postgres'}

READERS: dict[str, set[str]] = {
    'vector': {'src/db/engine.py'},
    'owner': {
        'src/db/roles.py',
        'src/db/schema_upgrade.py',
        'src/services/backup/runs.py',
    },
    'super': {
        'src/db/schema_upgrade.py',
        'src/services/backup/dump_restore.py',
        'src/services/backup/swap.py',
    },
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


H = 'docker/test/compose.yml'
BUILT = 'docker/test/compose.built.yml'
# Each overlay combination the repo uses (see test_overlay_render.py and the live
# harness's compose_file_args). The merged result is what a container really gets: an `!override`
# in an overlay can drop a mount that the base file holds.
MERGED_COMBINATIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    'prod-base': ('docker-compose.yml', ()),
    'prod-dev': ('docker-compose.yml', ('docker-compose.dev.yml',)),
    'prod-ingest-focus': ('docker-compose.yml', ('docker-compose.ingest-focus.yml',)),
    'prod-faces-off': ('docker-compose.yml', ('docker-compose.faces-off.yml',)),
    'prod-gpu-clustering': (
        'docker-compose.yml',
        ('docker-compose.dev.yml', 'docker-compose.gpu-clustering.yml'),
    ),
    'prod-pgbouncer': ('docker-compose.yml', ('docker-compose.pgbouncer.yml',)),
    'harness-base': (H, ()),
    'harness-built': (H, (BUILT,)),
    'harness-scale': (H, ('docker/test/compose.scale.yml',)),
}


def _merged_mounted_roles(service: dict[str, Any]) -> set[str]:
    targets = {v.get('target', '') for v in service.get('volumes') or []}
    roles: set[str] = set()
    for target in targets:
        if target == SECRET_DIR:
            roles |= ALL_ROLES
        elif target.startswith(f'{SECRET_DIR}/') and target.endswith('_password'):
            roles.add(target.rsplit('/', 1)[1].removesuffix('_password'))
    return roles


@pytest.mark.parametrize('name', sorted(MERGED_COMBINATIONS))
def test_merged_overlay_keeps_each_services_roles(name: str) -> None:
    if not shutil.which('docker'):
        pytest.skip('docker CLI not installed')
    base, overlays = MERGED_COMBINATIONS[name]
    env = {'OP_TEST_IMAGE_TAG': 'x1', 'VERIFY_COMPOSE_PROJECT': 'op-merged-check'}
    services = render(env, base, *overlays)
    expected = SERVICE_ROLES[base]
    problems = []
    for svc_name, service in services.items():
        if svc_name in OTHER_HOLDERS:
            continue
        mounted = _merged_mounted_roles(service)
        variables = _variable_roles(service)
        if svc_name in expected:
            want = expected[svc_name]
            if mounted != want or variables != want:
                problems.append(
                    f'{svc_name}: mounts {sorted(mounted)}, sets {sorted(variables)},'
                    f' wants {sorted(want)}'
                )
        elif mounted - {'app'} or variables - {'app'}:
            problems.append(f'{svc_name}: unmapped service holds {sorted(mounted | variables)}')
    assert not problems, f'{name}:\n' + '\n'.join(problems)
