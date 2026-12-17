"""The Postgres + Valkey + Celery services of the B2 control plane (offline: raw compose YAML).

Docs: https://docs.docker.com/reference/compose-file/services/ (depends_on, deploy, healthcheck),
https://docs.docker.com/compose/how-tos/use-secrets/ (secrets as read-only files).
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_compose, _services, overlay


NEW = (
    'postgres',
    'valkey',
    'db-migrate',
    'jobs-worker',
    'periodic-worker',
    'open-vocab-worker',
    'cluster-worker',
    'library-worker',
    'jobs-beat',
    'flower',
)
CELERY_WORKERS = (
    'jobs-worker',
    'interactive-worker',
    'periodic-worker',
    'open-vocab-worker',
    'cluster-worker',
    'library-worker',
    'library-scan-worker',
)
# Python services that run the application image (db-migrate is the one that migrates).
PYTHON_SERVICES = (
    'api-py',
    'jobs-worker',
    'periodic-worker',
    'open-vocab-worker',
    'cluster-worker',
    'library-worker',
    'library-scan-worker',
    'jobs-beat',
    'flower',
    'curation-detection-worker',
    'curation-vlm-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
)
# Celery's worker_soft_shutdown_timeout (02b section 7.1); the grace period must outlast it.
SOFT_SHUTDOWN_S = 30
MIN_GRACE_S = SOFT_SHUTDOWN_S + 30


def _svc(name: str) -> dict[str, Any]:
    return _services()[name]


def _command(name: str) -> str:
    cmd = _svc(name).get('command') or []
    return cmd if isinstance(cmd, str) else ' '.join(str(c) for c in cmd)


def _env(name: str) -> dict[str, str]:
    env = _svc(name).get('environment') or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return {e.split('=', 1)[0]: e.split('=', 1)[1] if '=' in e else '' for e in env}


def _depends(name: str) -> dict[str, str]:
    dep = _svc(name).get('depends_on') or {}
    if isinstance(dep, list):
        return dict.fromkeys(dep, 'service_started')
    return {k: v.get('condition', 'service_started') for k, v in dep.items()}


def _mem_limit(name: str) -> str:
    return str(_svc(name)['deploy']['resources']['limits']['memory'])


@pytest.mark.parametrize('name', NEW)
def test_new_services_exist_and_have_no_container_name(name: str) -> None:
    assert name in _services()
    assert 'container_name' not in _svc(name), 'D-54: new services are scalable, no fixed name'


def test_postgres_volume_connections_and_tcp_healthcheck() -> None:
    pg = _svc('postgres')
    assert 'openprocessor-pg:/var/lib/postgresql' in pg['volumes']
    assert re.search(r'max_connections=\$\{OP_PG_MAX_CONNECTIONS:-400\}', _command('postgres'))
    assert 'password_encryption=scram-sha-256' in _command('postgres')
    assert 'random_page_cost=1.1' in _command('postgres')
    probe = ' '.join(pg['healthcheck']['test'])
    assert 'pg_isready' in probe
    assert '-h 127.0.0.1' in probe, 'the socket-only first-init server must not count as ready'
    version = (REPO_ROOT / 'VERSION').read_text().strip()
    assert pg['image'] == (
        '${OP_POSTGRES_IMAGE:-${OP_IMAGE_REPO:-davidamacey}/openprocessor-postgres:'
        f'${{OP_IMAGE_TAG:-{version}}}}}'
    ), 'the image built from docker/postgres (pgvector plus VectorChord)'
    assert 'ports' not in pg


def test_postgres_memory_settings_are_env_knobs_with_defaults_for_a_16_gb_host() -> None:
    """One place (the command) holds every memory setting, each an env knob the installer sizes
    from the host (scripts/lib/host_sizing.sh); the defaults are the 16 GB host's values."""
    cmd = _command('postgres')
    for setting, knob, default in (
        ('shared_buffers', 'OP_PG_SHARED_BUFFERS', '1GB'),
        ('effective_cache_size', 'OP_PG_EFFECTIVE_CACHE_SIZE', '3GB'),
        ('work_mem', 'OP_PG_WORK_MEM', '16MB'),
        ('maintenance_work_mem', 'OP_PG_MAINTENANCE_WORK_MEM', '256MB'),
    ):
        assert f'{setting}=${{{knob}:-{default}}}' in cmd, setting
    assert _svc('postgres')['deploy']['resources']['limits']['memory'] == '${OP_PG_MEM_LIMIT:-4g}'


def test_postgres_keeps_a_full_statement_window_and_logs_lock_waits() -> None:
    cmd = _command('postgres')
    assert 'pg_stat_statements.max=10000' in cmd
    assert 'log_lock_waits=on' in cmd


def test_postgres_records_statement_statistics_and_the_plan_of_slow_statements() -> None:
    cmd = _command('postgres')
    assert 'shared_preload_libraries=vchord,pg_stat_statements,auto_explain' in cmd
    assert 'track_io_timing=on' in cmd
    assert re.search(r'auto_explain\.log_min_duration=\d+ms', cmd)
    assert 'auto_explain.log_analyze' not in cmd, 'ANALYZE times every node of every statement'


def test_valkey_is_durable_bounded_and_unpublished() -> None:
    vk = _svc('valkey')
    cmd = _command('valkey')
    assert '--appendonly yes' in cmd
    assert '--maxmemory-policy noeviction' in cmd
    assert '--maxmemory ${OP_VALKEY_MAXMEMORY:-1gb}' in cmd
    assert 'ports' not in vk
    assert 'openprocessor-queue:/data' in vk['volumes']
    assert vk['image'].startswith('${VALKEY_IMAGE:-valkey/valkey:9.2.1-alpine3.24@sha256:')
    probe = ' '.join(vk['healthcheck']['test'])
    assert 'REDISCLI_AUTH' in probe, 'the password must not be in argv'


def test_only_flower_publishes_a_port_and_on_loopback_by_default() -> None:
    for name in NEW:
        ports = _svc(name).get('ports')
        if name == 'flower':
            assert ports
            assert all(str(p).startswith('${OP_BIND_ADDRESS:-127.0.0.1}:') for p in ports)
            assert _svc(name)['profiles'] == ['monitoring']
        else:
            assert not ports, name


@pytest.mark.parametrize('name', CELERY_WORKERS)
def test_celery_workers_remap_sigterm_and_have_a_grace_period(name: str) -> None:
    assert _env(name)['REMAP_SIGTERM'] == 'SIGQUIT'
    grace = str(_svc(name)['stop_grace_period'])
    match = re.fullmatch(r'(?:\$\{OP_STOP_GRACE_JOBS:-(\d+)\}|(\d+))s', grace)
    assert match, grace
    assert int(match.group(1) or match.group(2)) >= MIN_GRACE_S


def test_jobs_worker_recycles_children_on_memory_and_count() -> None:
    cmd = _command('jobs-worker')
    assert '-Q jobs' in cmd
    assert '--max-memory-per-child=${OP_JOBS_MAX_MEMORY_PER_CHILD_KB:-8000000}' in cmd
    assert '--max-tasks-per-child=50' in cmd
    assert '--concurrency=${OP_JOBS_CONCURRENCY:-4}' in cmd


def test_no_worker_shares_the_api_prometheus_multiproc_dir() -> None:
    api_dir = _env('api-py')['PROMETHEUS_MULTIPROC_DIR']
    for name in (*CELERY_WORKERS, 'jobs-beat'):
        theirs = _env(name).get('PROMETHEUS_MULTIPROC_DIR')
        assert theirs != api_dir, name
    # a worker that sets one has its own tmpfs for it
    for name in CELERY_WORKERS:
        d = _env(name).get('PROMETHEUS_MULTIPROC_DIR')
        if d:
            assert any(str(t).startswith(d) for t in _svc(name).get('tmpfs', [])), name


@pytest.mark.parametrize('name', PYTHON_SERVICES)
def test_python_services_wait_for_migration_and_the_stores(name: str) -> None:
    dep = _depends(name)
    assert dep.get('db-migrate') == 'service_completed_successfully'
    assert dep.get('postgres') == 'service_healthy'
    assert dep.get('valkey') == 'service_healthy'
    if name != 'api-py':  # the engine waits for api-py (state volume), so api-py cannot wait for it
        assert dep.get('frame-engine') == 'service_healthy'


def test_db_migrate_waits_on_postgres_and_runs_once() -> None:
    svc = _svc('db-migrate')
    dep = _depends('db-migrate')
    assert dep == {'volumes-init': 'service_completed_successfully', 'postgres': 'service_healthy'}
    assert svc['restart'] == 'no'
    assert _command('db-migrate') == 'python -m scripts.db.migrate upgrade'


def test_api_replicas_come_from_one_env_knob() -> None:
    assert _svc('api-py')['deploy']['replicas'] == '${OP_API_REPLICAS:-1}'


@pytest.mark.parametrize(
    ('name', 'var'),
    [
        ('postgres', 'OP_PG_MEM_LIMIT'),
        ('valkey', None),
        ('jobs-worker', 'OP_JOBS_MEM_LIMIT'),
        ('periodic-worker', 'OP_PERIODIC_MEM_LIMIT'),
        ('jobs-beat', 'OP_BEAT_MEM_LIMIT'),
    ],
)
def test_memory_limits_come_from_env(name: str, var: str | None) -> None:
    limit = _mem_limit(name)
    assert '${' in limit
    if var:
        assert var in limit


def test_secrets_are_mounted_read_only_as_directories() -> None:
    for name, mount in (
        (
            'postgres',
            '${OP_SECRETS_DIR:-./secrets}/postgres/super_password:/run/secrets/op_pg/super_password:ro',
        ),
        ('valkey', '${OP_SECRETS_DIR:-./secrets}/valkey:/run/secrets/op_valkey:ro'),
        ('flower', '${OP_SECRETS_DIR:-./secrets}/flower:/run/secrets/op_flower:ro'),
        ('db-migrate', '${OP_SECRETS_DIR:-./secrets}/postgres:/run/secrets/op_pg:ro'),
    ):
        assert mount in _svc(name)['volumes'], name


def test_named_volumes_added_and_jobs_volume_kept_until_stage_6() -> None:
    vols = _load_compose()['volumes']
    assert 'openprocessor-pg' in vols
    assert 'openprocessor-queue' in vols


def test_the_unhealthy_comment_is_in_the_compose_file() -> None:
    from compose._helpers import COMPOSE_PATH

    text = COMPOSE_PATH.read_text()
    assert 'nothing acts on `unhealthy`; `restart:` fires only when the main process exits' in text


def test_valkey_runs_as_the_installing_user_and_reads_its_conf_in_place() -> None:
    """Rule B (spikes S0 and S1): the image drops to uid 999, which cannot read a mode-600 conf of
    the installing user, so the service runs as that user instead and needs no capability."""
    vk = _svc('valkey')
    assert vk['user'] == '${OP_UID:-1000}:${OP_GID:-1000}'
    assert 'entrypoint' not in vk
    assert vk['command'][1] == '/run/secrets/op_valkey/valkey.conf'
    assert '${OP_SECRETS_DIR:-./secrets}/valkey:/run/secrets/op_valkey:ro' in vk['volumes']


def _overlay(path: str) -> dict[str, Any]:
    from compose._helpers import REPO_ROOT, _load_yaml

    return _load_yaml(REPO_ROOT / path)


DEV_PYTHON = (
    'cluster-worker',
    'library-worker',
    'library-scan-worker',
    'db-migrate',
    'jobs-worker',
    'periodic-worker',
    'open-vocab-worker',
    'jobs-beat',
    'flower',
)


@pytest.mark.parametrize('name', DEV_PYTHON)
def test_dev_overlay_builds_and_mounts_source_for_the_new_python_services(name: str) -> None:
    svc = _overlay('deploy/compose/docker-compose.dev.yml')['services'][name]
    assert svc['build']['target'] == 'api'
    assert './src:/app/src:ro' in svc['volumes']
    assert './scripts:/app/scripts:ro' in svc['volumes']


def test_dev_overlay_says_celery_does_not_hot_reload() -> None:

    text = (overlay('dev')).read_text()
    assert 'Celery does not hot-reload' in text
    assert 'restart jobs-worker' in text


HARNESS_NEW = ('postgres', 'valkey', 'db-migrate', 'jobs-worker', 'periodic-worker', 'jobs-beat')


@pytest.mark.parametrize('name', HARNESS_NEW)
def test_live_harness_runs_the_control_plane_without_fixed_names_or_host_ports(name: str) -> None:
    harness = _overlay('docker/test/compose.yml')
    svc = harness['services'][name]
    assert 'container_name' not in svc, 'the harness scales jobs-worker with --scale'
    assert 'ports' not in svc
    assert harness['name'] == 'op-live-verify'


def test_live_harness_postgres_preloads_the_statistics_modules_like_production() -> None:
    cmd = _overlay('docker/test/compose.yml')['services']['postgres']['command']
    joined = ' '.join(cmd)
    assert 'shared_preload_libraries=vchord,pg_stat_statements,auto_explain' in joined
    assert 'track_io_timing=on' in joined


def test_live_harness_postgres_is_built_from_the_products_dockerfile() -> None:
    pg = _overlay('docker/test/compose.yml')['services']['postgres']
    assert pg['build'] == {'context': '../postgres'}
    assert pg['image'] == '${VERIFY_CONTAINER_PREFIX:-op-verify}-postgres:latest'


def test_the_dev_overlay_builds_postgres_from_its_dockerfile() -> None:
    assert _overlay('deploy/compose/docker-compose.dev.yml')['services']['postgres']['build'] == {
        'context': 'docker/postgres'
    }


def test_live_harness_api_waits_for_the_migration_and_never_mounts_the_docker_socket() -> None:
    from compose._helpers import REPO_ROOT

    harness = _overlay('docker/test/compose.yml')
    assert harness['services']['api']['depends_on']['db-migrate']['condition'] == (
        'service_completed_successfully'
    )
    assert 'docker.sock' not in (REPO_ROOT / 'docker/test/compose.yml').read_text().replace(
        '/var/run/docker.sock is NEVER mounted', ''
    )


def test_cluster_worker_consumes_only_cluster_and_recycles_every_task() -> None:
    cmd = _command('cluster-worker')
    assert '-Q cluster ' in cmd
    assert '-c 1' in cmd
    assert '--max-tasks-per-child=1' in cmd
    assert _svc('cluster-worker')['profiles'] == ['curation']


def test_library_worker_consumes_only_library_and_recycles_every_task() -> None:
    cmd = _command('library-worker')
    assert '-Q library ' in cmd
    assert '-c 1' in cmd
    assert '--max-tasks-per-child=1' in cmd
    assert 'profiles' not in _svc('library-worker')  # core: always up, so a library job never waits


def test_library_scan_worker_consumes_only_the_scan_queue_with_slots_for_several_libraries() -> (
    None
):
    cmd = _command('library-scan-worker')
    assert '-Q library_scan ' in cmd
    # One slot would let a single library's hour-long scan hold every other library's scan.
    slots = re.search(r'-c (\d+)\b', cmd)
    assert slots is not None
    assert int(slots.group(1)) >= 2
    assert '--max-tasks-per-child=1' in cmd
    assert 'profiles' not in _svc(
        'library-scan-worker'
    )  # core: always up, so a scan never waits for a profile


def test_library_scan_worker_is_cpu_only() -> None:
    svc = _svc('library-scan-worker')
    assert 'devices' not in str(svc.get('deploy', {}))
    assert not any('GPU' in e or 'CUDA' in e for e in _env('library-scan-worker'))
    assert 'runtime' not in svc


def test_library_worker_is_cpu_only() -> None:
    svc = _svc('library-worker')
    assert 'devices' not in str(svc.get('deploy', {}))
    assert not any('GPU' in e or 'CUDA' in e for e in _env('library-worker'))
    assert 'runtime' not in svc


def test_cluster_worker_is_cpu_only() -> None:
    svc = _svc('cluster-worker')
    assert 'devices' not in str(svc.get('deploy', {}))
    assert not any('GPU' in e or 'CUDA' in e for e in _env('cluster-worker'))
    assert 'runtime' not in svc


def test_live_harness_valkey_uses_the_same_user_rule() -> None:
    vk = _overlay('docker/test/compose.yml')['services']['valkey']
    assert vk['user'] == '1000:1000'
    assert 'entrypoint' not in vk
