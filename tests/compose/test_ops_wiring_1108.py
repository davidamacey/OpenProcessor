"""Arbiter socket group, pinned PgBouncer, pg_dump in the image, the periodic worker without dump wiring.

Docs: https://docs.docker.com/reference/compose-file/services/#group_add,
https://www.postgresql.org/docs/current/app-pgdump.html (a dump needs the server's major version).
"""

from __future__ import annotations

import re

from compose._helpers import REPO_ROOT, _load_yaml, overlay, render


def test_the_arbiter_worker_joins_the_socket_group() -> None:
    files = ('docker-compose.yml', 'deploy/compose/docker-compose.gpu-arbiter.yml')
    assert render({'OP_DOCKER_GID': '131'}, *files)['gpu-arbiter-worker']['group_add'] == ['131']
    assert render({}, *files)['gpu-arbiter-worker']['group_add'] == ['999']


def test_no_other_service_gets_the_socket_group() -> None:
    files = ('docker-compose.yml', 'deploy/compose/docker-compose.gpu-arbiter.yml')
    services = render({}, *files)
    assert [n for n, s in services.items() if s.get('group_add')] == ['gpu-arbiter-worker']


def test_pgbouncer_image_is_pinned_by_digest() -> None:
    image = _load_yaml(overlay('pgbouncer'))['services']['pgbouncer']['image']
    assert re.search(r'@sha256:[0-9a-f]{64}\}$', image), image


def test_the_api_image_has_the_postgres_18_client() -> None:
    dockerfile = (REPO_ROOT / 'Dockerfile').read_text()
    base = dockerfile.split(' AS base', 1)[1].split('FROM ', 1)[0]
    assert 'postgresql-client-18' in base
    postgres = (REPO_ROOT / 'docker/postgres/Dockerfile').read_text()
    assert re.search(r'^ARG BASE=pgvector/pgvector:\S+-pg18-', postgres, re.MULTILINE)


def test_the_periodic_worker_holds_no_dump_wiring_and_no_owner_secret() -> None:
    service = render({})['periodic-worker']
    env = service['environment']
    assert not {k for k in env if k.startswith(('OP_DB_BACKUP', 'OP_DB_OWNER'))}
    targets = {v['target'] for v in service['volumes']}
    assert not {t for t in targets if t.endswith('owner_password') or t == '/backups/postgres'}


def test_only_the_backup_worker_mounts_the_owner_secret() -> None:
    holders = {
        name
        for name, service in render({}).items()
        if any(v['target'].endswith('owner_password') for v in service.get('volumes') or [])
    }
    assert holders == {'backup-worker'}


def test_the_cluster_worker_has_the_app_role_and_queue_secrets() -> None:
    env = render({})['cluster-worker']['environment']
    assert env['OP_DB_APP_PASSWORD_FILE'] == '/run/secrets/op_pg/app_password'
    assert env['OP_QUEUE_PASSWORD_FILE'] == '/run/secrets/op_valkey/password'


def test_arbiter_and_claim_env_reach_the_services_that_read_it() -> None:
    env = {
        'OP_GPU_ARBITER_CONTAINERS': 'vlm',
        'OP_BAKEOFF_HOST_GPUS': '2',
        'OP_TRAIN_GPU_ORDER': '2',
    }
    services = render(env, 'docker-compose.yml', 'deploy/compose/docker-compose.gpu-arbiter.yml')

    def environment(name: str) -> dict[str, str]:
        raw = services[name]['environment']
        return raw if isinstance(raw, dict) else dict(e.split('=', 1) for e in raw)

    arbiter = environment('gpu-arbiter-worker')
    assert arbiter['OP_GPU_ARBITER_CONTAINERS'] == 'vlm'
    assert arbiter['OP_BAKEOFF_HOST_GPUS'] == '2'
    assert environment('jobs-worker')['OP_TRAIN_GPU_ORDER'] == '2'
    assert environment('jobs-worker')['OP_GPU_ARBITER_CONTAINERS'] == 'vlm'
    assert 'hostname' not in services['gpu-arbiter-worker']
