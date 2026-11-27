"""The vector benchmark stack (docker/bench/vectordb/compose.yml): the vchord candidate."""

from __future__ import annotations

import re

import yaml

from tests.compose._helpers import REPO_ROOT


COMPOSE = REPO_ROOT / 'docker/bench/vectordb/compose.yml'


def _services() -> dict[str, dict]:
    return yaml.safe_load(COMPOSE.read_text())['services']


def test_vchord_image_is_the_pg18_release_pinned_by_tag_and_digest() -> None:
    image = _services()['vchord']['image']
    assert re.fullmatch(
        r'tensorchord/vchord-postgres:pg18-v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}', image
    )


def test_vchord_preloads_the_library_and_has_its_own_port_volume_and_profile() -> None:
    services = _services()
    vchord = services['vchord']
    assert 'shared_preload_libraries=vchord.so' in ' '.join(vchord['command'].split())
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
