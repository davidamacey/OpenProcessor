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


PRODUCT_DOCKERFILE = REPO_ROOT / 'docker/postgres/Dockerfile'
PRODUCT_BUILD = {'context': '../../postgres'}


def test_both_postgres_arms_run_the_products_own_image_so_they_differ_only_by_index() -> None:
    """One image for the product and both PostgreSQL arms (pgvector HNSW, VectorChord vchordrq): the
    product's docker/postgres build, not a second Dockerfile and not the unmaintained vendor image."""
    services = _services()
    for name in ('pgvector', 'vchord'):
        assert services[name]['build'] == PRODUCT_BUILD, name
        assert services[name]['image'] == 'openprocessor-bench-postgres:local', name
        assert services[name]['volumes'] == [
            f'{"pg" if name == "pgvector" else name}_data:/var/lib/postgresql'
        ]
    assert not (COMPOSE.parent / 'vchord').exists(), 'the bench keeps no Dockerfile of its own'
    assert (
        COMPOSE.parent / PRODUCT_BUILD['context'] / 'Dockerfile'
    ).resolve() == PRODUCT_DOCKERFILE


def test_the_product_image_adds_the_fork_release_for_pg18_checked_by_sha256() -> None:
    text = PRODUCT_DOCKERFILE.read_text()
    base = re.search(r'^ARG BASE=(\S+)$', text, re.MULTILINE)
    assert base
    assert base.group(1).startswith('pgvector/pgvector:0.8.7-pg18-trixie@sha256:')
    version = re.search(r'^ARG VCHORD_VERSION=(\S+)$', text, re.MULTILINE)
    digest = re.search(r'^ARG VCHORD_SHA256=([0-9a-f]{64})$', text, re.MULTILINE)
    assert version
    assert digest, 'the download must carry its SHA-256'
    assert (
        'https://github.com/pgsty/vchord/releases/download/${VCHORD_VERSION}/'
        'postgresql-18-vchord_${VCHORD_VERSION}-1_amd64.deb'
    ) in text
    assert 'sha256sum -c -' in text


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
