"""A service that gives in-flight requests time to finish on SIGTERM must be given that long to stop.

Compose sends SIGTERM and, after ``stop_grace_period`` (10 s when unset), SIGKILL
(https://docs.docker.com/reference/compose-file/services/#stop_grace_period). A uvicorn started
with ``--timeout-graceful-shutdown=30`` drains for up to 30 s, so a grace period under that cuts
the requests it was draining: a bulk-ingest batch killed after one of its commit groups answers
the sender nothing, and the sender sends it again.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from compose._helpers import REPO_ROOT, _load_yaml


if TYPE_CHECKING:
    from pathlib import Path


GRACEFUL = re.compile(r'--timeout-graceful-shutdown(?:=|\s+)(\d+)')
# compose's own default
DEFAULT_GRACE_S = 10
DURATION = re.compile(r'(?:\$\{[A-Z_0-9]+:-(\d+)\}|(\d+))(s|m)')


def _seconds(value: Any) -> int:
    """Seconds of a ``stop_grace_period`` such as ``35s`` or ``${OP_STOP_GRACE_JOBS:-60}s``."""
    found = DURATION.fullmatch(str(value))
    assert found is not None, f'unreadable stop_grace_period {value!r}'
    return int(found.group(1) or found.group(2)) * (60 if found.group(3) == 'm' else 1)


def _command_text(service: dict[str, Any]) -> str:
    command = service.get('command') or ''
    return ' '.join(map(str, command)) if isinstance(command, list) else str(command)


def _compose_files() -> list[Path]:
    return sorted(REPO_ROOT.glob('docker-compose*.yml'))


def _drain_and_grace() -> dict[str, tuple[int, int]]:
    """``{service: (longest graceful-shutdown timeout, longest stop_grace_period)}`` over every
    compose file (an overlay merges into the base, so the longest of each is what runs)."""
    found: dict[str, tuple[int, int]] = {}
    for path in _compose_files():
        for name, service in (_load_yaml(path).get('services') or {}).items():
            drains = [int(n) for n in GRACEFUL.findall(_command_text(service))]
            drain, grace = found.get(name, (0, 0))
            if 'stop_grace_period' in service:
                grace = max(grace, _seconds(service['stop_grace_period']))
            found[name] = (max([drain, *drains]), grace)
    return found


def test_the_checked_services_include_the_python_api() -> None:
    drain, _ = _drain_and_grace()['api-py']
    assert drain == 30


def test_every_service_that_drains_on_sigterm_may_take_longer_to_stop_than_it_drains() -> None:
    short = {
        name: f'drains {drain} s, may stop in {grace or DEFAULT_GRACE_S} s'
        for name, (drain, grace) in _drain_and_grace().items()
        if drain and (grace or DEFAULT_GRACE_S) <= drain
    }
    assert not short, short
