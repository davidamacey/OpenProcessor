"""Docker interactions of the control-plane live checks: one small module, every call bounded.

Every call goes through ``docker compose -p <project> -f docker/test/compose.yml`` with the
project name of the harness (``VERIFY_COMPOSE_PROJECT``), so a check can only touch the
disposable stack. Docs: https://docs.docker.com/reference/cli/docker/compose/
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from tests.live import conftest
from tests.live._run import run_logged


if TYPE_CHECKING:
    import subprocess


DEFAULT_TIMEOUT_S = 120
PG_USER = 'op_super'
PG_DB = 'openprocessor'


def compose(
    *args: str,
    stdin: str | None = None,
    check: bool = True,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    """``docker compose -p NAME -f docker/test/compose.yml ARGS``; raises on a non-zero exit."""
    return conftest.compose(*args, stdin=stdin, check=check, timeout=timeout)


def service_states() -> dict[str, dict[str, Any]]:
    """``docker compose ps -a`` as ``{service: {State, ExitCode, ...}}`` (one row per service)."""
    out = compose('ps', '-a', '--format', 'json').stdout
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    return {row['Service']: row for row in rows}


def service_hostnames(service: str) -> set[str]:
    """The hostname of every running container of the service (all replicas)."""
    ids = compose('ps', '-q', service).stdout.split()
    if not ids:
        raise AssertionError(f'no running container for service {service}')
    out = run_logged(
        ['docker', 'inspect', '--format', '{{.Config.Hostname}}', *ids], timeout=DEFAULT_TIMEOUT_S
    ).stdout
    return set(out.split())


def kill(service: str) -> None:
    """``docker kill`` every container of the service (SIGKILL: no soft shutdown, no lease release)."""
    compose('kill', service)


def start(service: str) -> None:
    """Start a stopped or killed service container again (same container, same filesystem)."""
    compose('start', service)


def stop(service: str) -> None:
    """An orderly stop, with the service's own ``stop_grace_period`` as an install has."""
    compose('stop', service)


def remove_with_volumes(service: str) -> None:
    """Stop and delete the container and its anonymous volumes (a broker that comes back empty)."""
    compose('rm', '--stop', '--force', '--volumes', service)


def up(service: str) -> None:
    """Create and start one service without touching its dependencies."""
    compose('up', '-d', '--no-deps', '--wait', service, timeout=180)


def psql(sql: str) -> str:
    """Run ``sql`` in the postgres container as the superuser over the local socket; tuples-only."""
    return compose(
        'exec', '-T', 'postgres', 'psql', '-U', PG_USER, '-d', PG_DB, '-At', '-c', sql
    ).stdout.strip()
