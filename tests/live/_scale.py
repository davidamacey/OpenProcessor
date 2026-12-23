"""The scale-out overlay of the live harness: the replica URLs and the reconfigure call.

``docker/test/compose.scale.yml`` puts an nginx in front of N ``api`` replicas and publishes one
port per replica (replica 1 and 2), so a check can move a client between two named replicas.
Start it as that file's header says; ``reconfigure`` re-creates the api and jobs-worker services
with another worker and replica count.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from tests.live.conftest import COMPOSE_FILE, COMPOSE_PROJECT, compose


SCALE_FILE = COMPOSE_FILE.parent / 'compose.scale.yml'
REPLICA1_URL = os.environ.get('VERIFY_REPLICA1_URL', 'http://localhost:14725')
REPLICA2_URL = os.environ.get('VERIFY_REPLICA2_URL', 'http://localhost:14726')
# `front` is re-created with the others: the overlay drops its published port, and a running
# front keeps holding VERIFY_API_PORT, so the proxy cannot bind it.
SCALED_SERVICES = ('api', 'jobs-worker', 'front', 'proxy')
# What the wait covers: two api replicas (30 s start period, then the health probe), the jobs
# worker (60 s start period) and the proxy, on a host that may be loaded. A full 13-test scale run
# took 441 s for all of its re-creations together.
WAIT_TIMEOUT_S = 360
PROCESS_MARGIN_S = 40


SCALED = (4, 2, 2)
"""The scaled configuration of the live checks: api workers, api replicas, jobs-worker replicas."""
_left_at: list[tuple[int, int, int]] = []
"""The counts this session left the stack scaled to (one entry), empty when it is not scaled."""


def require_replicas() -> None:
    """Fail (not skip) with the start command when the overlay is not up."""
    for url in (REPLICA1_URL, REPLICA2_URL):
        try:
            httpx.get(f'{url}/live', timeout=10.0).raise_for_status()
        except httpx.HTTPError as exc:
            raise AssertionError(
                f'replica {url} not reachable ({exc}); start the stack with '
                f'`docker compose -p {COMPOSE_PROJECT} -f docker/test/compose.yml '
                '-f docker/test/compose.scale.yml up -d --wait` and OP_API_REPLICAS=2'
            ) from exc


def _scale_env(**extra: str) -> dict[str, str]:
    return {**os.environ, 'VERIFY_COMPOSE_PROJECT': COMPOSE_PROJECT, **extra}


def reconfigure(*, workers: int, api_replicas: int, jobs_replicas: int) -> None:
    """Re-create the ``SCALED_SERVICES`` with the given counts and wait until healthy.

    Compose itself gives up at ``WAIT_TIMEOUT_S`` and says which container it was waiting for
    (``up --wait-timeout``); the process bound is a little above it, so a slow start ends in
    compose's message, not in a killed process with no output.
    """
    _left_at.clear()  # a re-creation that fails leaves no configuration to reuse
    compose(
        'up', '-d', '--wait', '--wait-timeout', str(WAIT_TIMEOUT_S), '--no-build', '--no-deps',
        '--force-recreate', *SCALED_SERVICES,
        extra_files=(SCALE_FILE,),
        env=_scale_env(
            API_WORKERS=str(workers),
            OP_API_REPLICAS=str(api_replicas),
            OP_JOBS_REPLICAS=str(jobs_replicas),
        ),
        timeout=WAIT_TIMEOUT_S + PROCESS_MARGIN_S,
    )  # fmt: skip
    _left_at.append((workers, api_replicas, jobs_replicas))


def ensure_scaled(*, workers: int, api_replicas: int, jobs_replicas: int) -> None:
    """``reconfigure``, unless this session left the stack at these counts and both replicas answer."""
    if _left_at == [(workers, api_replicas, jobs_replicas)]:
        try:
            require_replicas()
        except AssertionError:
            pass  # a healed or restarted stack: build it again
        else:
            return
    reconfigure(workers=workers, api_replicas=api_replicas, jobs_replicas=jobs_replicas)


def restore_base_stack() -> None:
    """Undo ``reconfigure`` when it ran: drop the proxy, put ``api`` / ``jobs-worker`` back to one container.

    The proxy publishes ``VERIFY_API_PORT``, so a later plain ``up --force-recreate api`` (the API
    restart check in test_live_vlm.py) cannot bind it while the overlay's proxy is still there.
    ``front`` is re-created too, so it publishes the port again.
    """
    _left_at.clear()
    env = _scale_env()
    proxy = compose('ps', '-q', 'proxy', extra_files=(SCALE_FILE,), env=env, timeout=60)
    if not proxy.stdout.strip():
        return
    compose('rm', '-sf', 'proxy', extra_files=(SCALE_FILE,), env=env, timeout=WAIT_TIMEOUT_S)
    compose(
        'up', '-d', '--wait', '--wait-timeout', str(WAIT_TIMEOUT_S), '--no-build', '--no-deps',
        '--force-recreate', '--scale', 'api=1', '--scale', 'jobs-worker=1',
        'api', 'jobs-worker', 'front',
        env=env,
        timeout=WAIT_TIMEOUT_S + PROCESS_MARGIN_S,
    )  # fmt: skip


def exec_json(code: str, service: str = 'api', index: int = 1) -> Any:
    """Run ``code`` in replica ``index`` of ``service``; return the last stdout line parsed as JSON."""
    import json

    proc = compose('exec', '-T', '--index', str(index), service, 'python', '-c', code)
    return json.loads(proc.stdout.strip().splitlines()[-1])
