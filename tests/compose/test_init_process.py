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

from typing import Any

from compose._helpers import REPO_ROOT, _load_yaml


def _services() -> dict[str, dict[str, Any]]:
    """Base file plus every shipped overlay; `init` counts when any file sets it."""
    merged: dict[str, dict[str, Any]] = {}
    for path in sorted(REPO_ROOT.glob('docker-compose*.yml')):
        for name, service in (_load_yaml(path).get('services') or {}).items():
            entry = merged.setdefault(name, {})
            entry['init'] = entry.get('init') is True or (service or {}).get('init') is True
    return merged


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
    # exec'd as PID 1 on purpose: the frame engine runs under an init and Triton must not share its
    # process id, which CUDA IPC refuses (test_frame_engine_service).
    'triton-server': "exec'd as PID 1; TensorRT models only, so no backend stubs to reap",
    # nginx master reaps its workers and handles SIGTERM.
    'cropwright': 'static nginx',
    'docs': 'static nginx',
}


def test_every_forking_service_runs_under_an_init() -> None:
    missing = [
        name for name, service in _services().items() if name not in EXEMPT and not service['init']
    ]
    assert not missing, f'services without init: true: {missing}'


def test_exempt_entries_name_real_services() -> None:
    assert set(EXEMPT) <= set(_services())


def test_exempt_services_do_not_also_set_init() -> None:
    doubled = [name for name in EXEMPT if _services()[name].get('init')]
    assert not doubled, f'one init is enough, drop the exemption or the flag: {doubled}'
