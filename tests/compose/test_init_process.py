"""Every service that runs a Python, Celery, shell or multi-process entrypoint runs under an init.

Rule: a container's PID 1 does not reap orphaned children and does not forward signals the way
an init does. A worker that forks (Celery prefork children, uvicorn workers, ExifTool, ffmpeg,
vLLM engine processes) leaves zombies, and `docker stop` can fail with
"PID ... is zombie and can not be killed" or "did not receive an exit event". Docker's fix is
`init: true` (https://docs.docker.com/reference/compose-file/services/#init), which runs tini
as PID 1. No product image ships its own init, so a service is exempt only when its process is a
single program that never forks long-lived helpers and handles its own signals. The exempt list
below states why for each entry; any service not listed must set `init: true`.
"""

from __future__ import annotations

import shutil
from functools import cache

import pytest

from compose._helpers import render


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')

BASE = 'docker-compose.yml'
# Every file list a service can run under. The merged result decides, not a file's own `init` (a later
# file wins in Compose: https://docs.docker.com/reference/compose-file/merge/): the home overlay sets
# `init: false` on the combined `api`, whose PID 1 is s6-overlay.
FILE_LISTS = (
    (BASE,),
    (BASE, 'deploy/compose/docker-compose.home.yml'),
    (BASE, 'deploy/compose/docker-compose.dev.yml'),
    (
        BASE,
        'deploy/compose/docker-compose.dev.yml',
        'deploy/compose/docker-compose.home.yml',
        'deploy/compose/docker-compose.home-dev.yml',
    ),
    (BASE, 'deploy/compose/docker-compose.gpu-arbiter.yml'),
    (BASE, 'deploy/compose/docker-compose.gpu-clustering.yml'),
    (BASE, 'deploy/compose/docker-compose.pgbouncer.yml'),
    (BASE, 'deploy/compose/docker-compose.docs.yml'),
)
# Overlays that need a setting to render at all.
RENDER_ENV = {
    'OP_DATA_DIR': '/srv/op-data',
    'OP_BACKUP_NAS_DIR': '/srv/nas',
    'OP_SOURCE_ROOT_HOST': '/srv/photos',
}


@cache
def _services() -> dict[str, list[tuple[tuple[str, ...], bool, list[str] | None]]]:
    """``{service: [(file list, init set, entrypoint)]}`` as Compose renders it, every profile on.

    Kept for the process: one call is eight ``docker compose config`` runs, and a test that asked for
    it once per exempt service ran them over a hundred times. The tests only read it."""
    found: dict[str, list[tuple[tuple[str, ...], bool, list[str] | None]]] = {}
    for files in FILE_LISTS:
        for name, service in render(RENDER_ENV, *files, profiles=None).items():
            found.setdefault(name, []).append(
                (files, service.get('init') is True, service.get('entrypoint'))
            )
    return found


EXEMPT = {
    # Go, C or static single-process servers that reap and signal correctly on their own.
    'postgres': 'official image: postgres is PID 1 and reaps its own backends',
    'backup-verify-db': 'the postgres image, as postgres: the entrypoint execs the server as PID 1',
    'valkey': 'single-process server',
    'pgbouncer': 'single-process C daemon',
    'node-exporter': 'single Go binary',
    'dcgm-exporter': 'single Go binary',
    'valkey-exporter': 'single Go binary',
    'prometheus': 'single Go binary (gateway-wrap execs it)',
    'grafana': 'single Go binary (gateway-wrap execs /run.sh, which execs grafana)',
    'loki': 'single Go binary',
    'alloy': 'single Go binary',
    # nginx master reaps its workers and handles SIGTERM.
    'cropwright': 'static nginx',
    'docs': 'static nginx',
}


# A service whose entrypoint is s6-overlay's /init has s6 as PID 1: it reaps, supervises and forwards
# signals itself, and Docker's init above it would take that place.
S6_ENTRYPOINT = ['/init']
HOME_LISTS = {files for files in FILE_LISTS if 'deploy/compose/docker-compose.home.yml' in files}


def test_every_forking_service_runs_under_an_init() -> None:
    missing = [
        f'{name} in {files}'
        for name, runs in _services().items()
        if name not in EXEMPT
        for files, has_init, entrypoint in runs
        if not has_init and entrypoint != S6_ENTRYPOINT
    ]
    assert not missing, f'services without init: true: {missing}'


def test_exempt_entries_name_real_services() -> None:
    assert set(EXEMPT) <= set(_services())


def test_exempt_services_do_not_also_set_init() -> None:
    doubled = [name for name in EXEMPT if any(has_init for _f, has_init, _e in _services()[name])]
    assert not doubled, f'one init is enough, drop the exemption or the flag: {doubled}'


def test_only_the_combined_api_of_the_home_layout_runs_s6_and_it_has_no_docker_init() -> None:
    """s6-overlay is PID 1 of the combined `api`; ``init: true`` would put tini above it."""
    under_s6 = {
        (name, files): has_init
        for name, runs in _services().items()
        for files, has_init, entrypoint in runs
        if entrypoint == S6_ENTRYPOINT
    }
    assert set(under_s6) == {('api', files) for files in HOME_LISTS}
    assert not any(under_s6.values())


def test_the_scale_layout_keeps_the_docker_init_on_the_front() -> None:
    api = {files: has_init for files, has_init, _e in _services()['api']}
    assert api[(BASE,)] is True
    assert api[(BASE, 'deploy/compose/docker-compose.home.yml')] is False
