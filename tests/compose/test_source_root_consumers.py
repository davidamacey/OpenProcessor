"""Every Python service of the deploy compose that mounts the photo source root says where it is.

``CurationConfig.source_root`` falls back to ``./data/images`` when ``OP_SOURCE_ROOT`` is unset, so a
service that mounts the folders at ``/data/source`` without the variable maps no source path to a
key: the library metadata scan failed every run of the install of 24 November with
``UnservablePathError: '/data/source/...' is not under a configured photo root``. Read from the
YAML alone. The live harness sets the variable once for every process (``x-process-env``).
"""

from __future__ import annotations

import re
from typing import Any

from tests.compose._helpers import REPO_ROOT, _load_yaml


SOURCE_TARGET = '/data/source'
PYTHON_IMAGES = re.compile(r'/openprocessor(-media)?:')


def _env(service: dict[str, Any]) -> dict[str, str]:
    env = service.get('environment') or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(e.split('=', 1) for e in env if '=' in e)


def _mounts_source(service: dict[str, Any]) -> bool:
    for volume in service.get('volumes') or []:
        target = volume.get('target') if isinstance(volume, dict) else None
        if target == SOURCE_TARGET or (
            isinstance(volume, str) and re.search(rf':{SOURCE_TARGET}(:\w+)?$', volume)
        ):
            return True
    return False


def test_every_python_service_that_mounts_the_source_root_sets_it() -> None:
    services = _load_yaml(REPO_ROOT / 'docker-compose.yml')['services']
    mounting = {
        n
        for n, s in services.items()
        if PYTHON_IMAGES.search(str(s.get('image', ''))) and _mounts_source(s)
    }
    assert {'api-py', 'library-worker', 'jobs-worker'} <= mounting
    allowed = {SOURCE_TARGET, f'${{OP_SOURCE_ROOT:-{SOURCE_TARGET}}}'}
    wrong = sorted(n for n in mounting if _env(services[n]).get('OP_SOURCE_ROOT') not in allowed)
    assert not wrong, f'no OP_SOURCE_ROOT={SOURCE_TARGET} on {wrong}'
