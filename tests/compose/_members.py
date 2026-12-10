"""What the files of the combined container's members say (``docker/app/s6-rc.d``), read for the tests.

The compose tests of the home layout need facts that live in the members' s6 source folders: the queues
each Celery member consumes, the time each takes to stop and what it waits for, the metrics port each
serves and the environment its run script sets. They read them here, from the files the image carries,
so a change to a run script is seen by every test that depends on it (plan 07 sections 3.1 and 3.4).
"""

from __future__ import annotations

import re
from pathlib import Path

from src.config.queue import TaskQueues


APP_RC = Path(__file__).resolve().parents[2] / 'docker' / 'app' / 's6-rc.d'

# `NAME=value` at the start of a line: how a run script sets what it exports.
_ASSIGNMENT = re.compile(r'^([A-Z][A-Z0-9_]*)=(\S*)$', re.M)
_METRICS_PORT_KEYS = (
    'OP_WORKER_METRICS_PORT',
    'OP_REGION_WORKER_METRICS_PORT',
    'OP_VLM_WORKER_METRICS_PORT',
)
_CURATION_QUEUES = (TaskQueues.CLUSTER, TaskQueues.AUTOLABEL, TaskQueues.ASSIST_LOOP)


def members() -> list[str]:
    """Every member, the oneshot included."""
    return sorted(p.name for p in APP_RC.iterdir())


def longruns() -> list[str]:
    return [m for m in members() if (APP_RC / m / 'run').is_file()]


def run_text(member: str) -> str:
    return (APP_RC / member / 'run').read_text(encoding='utf-8')


def run_environment(member: str) -> dict[str, str]:
    """The variables the run script of ``member`` sets for its program, with their values.

    ``member_metrics_dir`` (docker/app/lib/member.sh) exports ``PROMETHEUS_MULTIPROC_DIR`` for the
    member, so a call counts as setting it."""
    text = run_text(member)
    found = dict(_ASSIGNMENT.findall(text))
    if re.search(r'^member_metrics_dir ', text, re.M):
        found['PROMETHEUS_MULTIPROC_DIR'] = f'/run/op-prom/{member}'
    return found


def kill_s(member: str) -> int:
    """Seconds s6 waits after SIGTERM before SIGKILL (``timeout-kill``); 0 for the oneshot."""
    path = APP_RC / member / 'timeout-kill'
    return int(path.read_text()) // 1000 if path.is_file() else 0


def dependencies(member: str) -> tuple[str, ...]:
    folder = APP_RC / member / 'dependencies.d'
    return tuple(sorted(p.name for p in folder.iterdir())) if folder.is_dir() else ()


def metrics_ports() -> dict[str, int]:
    """``member -> port`` of the members that serve a metrics registry."""
    ports: dict[str, int] = {}
    for member in longruns():
        env = run_environment(member)
        for key in _METRICS_PORT_KEYS:
            if key in env:
                ports[member] = int(env[key])
    return ports


def queues(member: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(always, with the curation tier)`` queues of a Celery member: its ``-Q`` list and the ones its
    run script adds when ``OP_HOME_CURATION`` is set."""
    text = run_text(member)
    base = re.search(r'^queues=(\S+)$', text, re.M)
    if base is None:
        fixed = re.search(r'-Q (\S+)', text)
        return (tuple(fixed.group(1).split(',')), ()) if fixed else ((), ())
    extra = re.search(r'^\s+queues=\$queues,(\S+)$', text, re.M)
    return tuple(base.group(1).split(',')), tuple(extra.group(1).split(',')) if extra else ()
