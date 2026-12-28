"""The live harness gives each service exactly the secrets the deploy compose gives it.

The harness once mounted more than the deploy file did, so a service that opened a role the deploy
file never gave it passed every live test and failed on a clean install (the API lifespan opened the
vector role). Compared here, from the YAML alone: the set of ``/run/secrets/...`` targets of every
harness service against its deploy twin, and that every service that sets
``OP_DB_<ROLE>_PASSWORD_FILE`` mounts that file. The built-image overlay replaces volume lists, so
it is compared as well.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml


DEPLOY = 'docker-compose.yml'
HARNESS = 'docker/test/compose.yml'
BUILT = 'docker/test/compose.built.yml'
SECRETS = '/run/secrets'
SECRET_DIR = '/run/secrets/op_pg'
# The deploy file mounts the (empty) bucket credential folder in every store service. The harness
# reaches the same files under /verify-data/secrets/storage_s3 (every Python process mounts the whole
# data folder; the front mounts the folder itself), so this one folder is left out of the comparison.
BUCKET_SECRETS = {'/run/secrets/op_s3'}

# Harness services whose deploy twin has another name.
TWIN = {
    'api': 'api-py',
    'front': 'api',
    'assist-loop-worker': 'curation-assist-loop-worker',
    'autolabel-worker': 'curation-auto-label-worker',
    'detection-worker': 'curation-detection-worker',
    'eval-worker': 'curation-evaluator',
    'export-worker': 'model-export-worker',
    'probe-worker': 'curation-probe-worker',
    'trainer': 'curation-trainer',
}
# Test-only services: no deploy twin.
HARNESS_ONLY = {
    'arbiter-worker',
    'fake-segmenter',
    'fake-vlm',
    'harness-owner-email',
    'verify-data-init',
}


def _targets(service: dict[str, Any]) -> set[str]:
    """The ``/run/secrets/...`` mount targets of a service, in both mount syntaxes (a short-syntax
    source may hold ``${VAR:-x}``, so its target is read from the end)."""
    found: set[str] = set()
    for volume in service.get('volumes') or []:
        if isinstance(volume, dict):
            target = volume['target']
        else:
            match = re.search(r':(/[^:]+)(?::(?:ro|rw))?$', volume)
            target = match.group(1) if match else ''
        if target.startswith(SECRETS):
            found.add(target)
    return found


def _env_keys(service: dict[str, Any]) -> set[str]:
    env = service.get('environment') or {}
    if isinstance(env, list):
        return {item.split('=', 1)[0] for item in env}
    return set(env)


def _services(path: str) -> dict[str, dict[str, Any]]:
    return _load_yaml(REPO_ROOT / path)['services']


def _built_harness() -> dict[str, dict[str, Any]]:
    """The harness with the built-image overlay applied: a service the overlay lists replaces its
    volumes (the overlay uses ``!override``)."""
    merged = {name: dict(service) for name, service in _services(HARNESS).items()}
    for name, service in _services(BUILT).items():
        if 'volumes' in service:
            merged[name]['volumes'] = service['volumes']
    return merged


VIEWS = {
    'deploy': lambda: _services(DEPLOY),
    'harness': lambda: _services(HARNESS),
    'harness-built': _built_harness,
}


@pytest.mark.parametrize('view', ['harness', 'harness-built'])
def test_each_harness_service_mounts_the_secrets_of_its_deploy_twin(view: str) -> None:
    deploy = _services(DEPLOY)
    harness = VIEWS[view]()
    problems = []
    for name, service in harness.items():
        if name in HARNESS_ONLY:
            continue
        twin = TWIN.get(name, name)
        if twin not in deploy:
            problems.append(f'{name}: no deploy service {twin}; map it in TWIN or HARNESS_ONLY')
            continue
        mounted, expected = (
            _targets(service) - BUCKET_SECRETS,
            _targets(deploy[twin]) - BUCKET_SECRETS,
        )
        if mounted != expected:
            problems.append(
                f'{name}: mounts {sorted(mounted)}, but {twin} in {DEPLOY} mounts {sorted(expected)}'
            )
    assert not problems, f'{view}:\n' + '\n'.join(problems)


@pytest.mark.parametrize('view', sorted(VIEWS))
def test_a_service_that_names_a_password_file_mounts_it(view: str) -> None:
    problems = []
    for name, service in VIEWS[view]().items():
        mounted = _targets(service)
        for key in _env_keys(service):
            found = re.fullmatch(r'OP_DB_([A-Z]+)_PASSWORD_FILE', key)
            if not found:
                continue
            path = f'{SECRET_DIR}/{found.group(1).lower()}_password'
            if SECRET_DIR not in mounted and path not in mounted:
                problems.append(f'{name}: sets {key} but mounts neither {path} nor {SECRET_DIR}')
    assert not problems, f'{view}:\n' + '\n'.join(problems)
