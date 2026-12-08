"""Cropwright's nginx serves video bytes (``X-Accel-Redirect``): the compose mounts, ``frontend/nginx.conf`` and the
API's internal paths (``src/domain/accel_paths.py``) must name the same things.

Read from the YAML and the conf alone; no Docker runs. A drift here would not fail loudly in production: nginx
would answer 404 for the redirected path and fall back to the API stream, so playback would work and be slow.
"""

from __future__ import annotations

import re
from typing import Any

from src.domain import accel_paths
from tests.compose._helpers import REPO_ROOT, _services


CONF = (REPO_ROOT / 'frontend' / 'nginx.conf').read_text()


def _mounts(service: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Container path to (source, mode) of a short-syntax volume list."""
    found: dict[str, tuple[str, str]] = {}
    for entry in service.get('volumes') or []:
        # a `${VAR:-default}` holds a colon of its own: the source keeps the variable's name
        source, target, *mode = re.sub(r'\$\{([A-Z_]+)[^}]*\}', r'$\1', str(entry)).split(':')
        found[target] = (source, mode[0] if mode else 'rw')
    return found


def _alias_of(prefix: str) -> str:
    block = re.search(rf'location \^~ {re.escape(prefix)} \{{\n(.*?)\n    \}}', CONF, re.S)
    assert block, f'nginx.conf has no location {prefix}'
    alias = re.search(r'^\s*alias (\S+);', block.group(1), re.M)
    assert alias, f'{prefix} has no alias'
    return alias.group(1)


def test_cropwright_mounts_the_store_and_the_source_folder_read_only() -> None:
    services = _services()
    mounts = _mounts(services['cropwright'])
    api = _mounts(services['api-py'])
    assert mounts['/data/store'] == ('openprocessor-store', 'ro')
    assert api['/data/store'][0] == 'openprocessor-store'
    # the same host folder the API reads, so a source key names the same file in both containers
    assert mounts['/data/source'] == (api['/data/source'][0], 'ro')


def test_the_internal_locations_alias_those_mounts() -> None:
    assert _alias_of(accel_paths.STORE_PREFIX) == '/data/store/'
    assert _alias_of(accel_paths.SOURCE_PREFIX) == '/data/source/'


def test_the_header_nginx_sets_is_the_one_the_api_trusts() -> None:
    sets = re.findall(r'proxy_set_header (\S+) (x-accel-\S+);', CONF)
    assert sets == [('X-Accel-Support', accel_paths.SUPPORT_TOKEN)]
    assert accel_paths.SUPPORT_HEADER == 'x-accel-support'
    assert accel_paths.REDIRECT_HEADER == 'X-Accel-Redirect'
