"""The compose- and CLI-read control-plane settings are catalog rows with the default compose uses."""

from __future__ import annotations

import re

import pytest

from compose._helpers import COMPOSE_PATH, catalog_rows


KEYS = {
    'OP_PG_MAX_CONNECTIONS': '400',
    'OP_PG_SHARED_BUFFERS': '1GB',
    'OP_PG_EFFECTIVE_CACHE_SIZE': '3GB',
    'OP_PG_WORK_MEM': '16MB',
    'OP_PG_MAINTENANCE_WORK_MEM': '256MB',
    'OP_JOBS_CONCURRENCY': '4',
    'OP_JOBS_MAX_MEMORY_PER_CHILD_KB': '8000000',
    'OP_VALKEY_MAXMEMORY': '1gb',
    'OP_VALKEY_MEM_LIMIT': '2g',
    'OP_PG_MEM_LIMIT': '4g',
    'OP_JOBS_MEM_LIMIT': '24g',
    'OP_INTERACTIVE_CONCURRENCY': '2',
    'OP_INTERACTIVE_MEM_LIMIT': '4g',
    'OP_PERIODIC_MEM_LIMIT': '2g',
    'OP_BEAT_MEM_LIMIT': '512m',
    'OP_STOP_GRACE_JOBS': '60',
    'OP_UID': '1000',
    'OP_GID': '1000',
}


@pytest.mark.parametrize(('key', 'default'), sorted(KEYS.items()))
def test_each_key_is_a_catalog_row_with_the_documented_default(key: str, default: str) -> None:
    assert catalog_rows()[key]['default'] == default


def test_every_compose_default_matches_the_catalog_default() -> None:
    compose = COMPOSE_PATH.read_text()
    for key, default in KEYS.items():
        for found in re.findall(rf'\$\{{{key}:-([^}}]*)\}}', compose):
            assert found == default, f'{key}: compose {found!r} vs catalog {default!r}'
