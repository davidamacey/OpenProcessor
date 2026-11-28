"""The vector benchmark stack (docker/bench/vectordb/compose.yml): the vchord candidate."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import yaml

from tests.compose._helpers import REPO_ROOT, _load_yaml


if TYPE_CHECKING:
    from pathlib import Path


COMPOSE = REPO_ROOT / 'docker/bench/vectordb/compose.yml'


def _services_of(path: Path) -> dict[str, dict]:
    return _load_yaml(path)['services']


def _services() -> dict[str, dict]:
    return _services_of(COMPOSE)


DOCKERFILE = COMPOSE.parent / 'vchord' / 'Dockerfile'


def test_vchord_is_built_locally_not_pulled_from_the_unmaintained_vendor_image() -> None:
    service = _services()['vchord']
    assert service['build'] == './vchord'
    assert service['image'].startswith('openprocessor-bench-vchord:')


def test_vchord_image_starts_from_the_products_pinned_pgvector_image() -> None:
    product = _services_of(REPO_ROOT / 'docker-compose.yml')['postgres']['image']
    base = re.search(r'^FROM (\S+)$', DOCKERFILE.read_text(), re.MULTILINE)
    assert base
    assert base.group(1) == product
    assert '@sha256:' in product


def test_pgvector_arm_runs_the_products_image_so_the_arms_differ_only_by_extension() -> None:
    product = _services_of(REPO_ROOT / 'docker-compose.yml')['postgres']['image']
    arm = _services()['pgvector']
    assert arm['image'] == product
    assert arm['volumes'] == ['pg_data:/var/lib/postgresql']  # Postgres 18 keeps PGDATA below it


def test_vchord_package_is_the_fork_release_for_pg18_checked_by_sha256() -> None:
    text = DOCKERFILE.read_text()
    version = _services()['vchord']['image'].rsplit(':', 1)[1]
    add = re.search(r'ADD --checksum=sha256:([0-9a-f]{64}) \\\n\s+(https://\S+) \\\n', text)
    assert add, 'the download must carry its SHA-256'
    assert add.group(2) == (
        f'https://github.com/pgsty/vchord/releases/download/{version}/'
        f'postgresql-18-vchord_{version}-1_amd64.deb'
    )


def test_vchord_preloads_the_library_and_has_its_own_port_volume_and_profile() -> None:
    services = _services()
    vchord = services['vchord']
    assert 'shared_preload_libraries=vchord ' in ' '.join(vchord['command'].split())
    assert vchord['profiles'] == ['vchord']
    assert vchord['ports'] == ['127.0.0.1:4707:5432']
    others = {p for n, s in services.items() if n != 'vchord' for p in s.get('ports', [])}
    assert not {p.split(':')[1] for p in vchord['ports']} & {p.split(':')[1] for p in others}
    assert vchord['volumes'] == ['vchord_data:/var/lib/postgresql'], (
        'postgres 18 keeps PGDATA below this'
    )
    assert 'vchord_data' in yaml.safe_load(COMPOSE.read_text())['volumes']


def test_vchord_has_the_same_cpu_and_memory_budget_as_pgvector() -> None:
    services = _services()
    for key in ('cpus', 'mem_limit', 'shm_size'):
        assert services['vchord'][key] == services['pgvector'][key]
