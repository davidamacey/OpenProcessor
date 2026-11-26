"""Pin which services start by default, their profiles, command targets and healthchecks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from compose._helpers import REPO_ROOT, _services


# The curation worker services. Any
# service whose name starts with this prefix must also carry
# `profiles: [curation]` — see the loop in
# test_curation_services_carry_curation_profile for the general form.
_CURATION_WORKER_SERVICES = (
    'curation-detection-worker',
    'curation-vlm-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
)

# the monitoring stack used to
# start on a bare `docker compose up -d` alongside the core services --
# a surprise on a shared host (alloy mounts /var/run/docker.sock and tails
# EVERY container on the host; dcgm-exporter reserves `count: all` GPUs).
_MONITORING_SERVICES = (
    'prometheus',
    'grafana',
    'loki',
    'alloy',
    'node-exporter',
    'dcgm-exporter',
)


def _repo_relative_command_targets(command: Any) -> list[str]:
    """Pull repo-relative Python script/module paths out of a `command:`.

    Recognizes the two forms this compose file's Python services use:
    ``python -m dotted.module.path [args...]`` and
    ``python path/to/script.py [args...]``. A bare list or a shell
    string form (`"cmd arg arg"`) are both handled. Anything else
    (uvicorn's ``src.main:app`` ASGI string, tritonserver/prometheus/
    grafana flags, binary entrypoints) is not a repo Python path
    invocation and yields nothing.
    """
    if command is None:
        return []
    tokens = command.split() if isinstance(command, str) else [str(t) for t in command]
    if not tokens:
        return []
    exe = Path(tokens[0]).name
    if not exe.startswith('python'):
        return []
    rest = tokens[1:]
    if not rest:
        return []
    if rest[0] == '-m' and len(rest) > 1:
        module = rest[1]
        return [module.replace('.', '/')]
    if rest[0].endswith('.py'):
        return [rest[0]]
    return []


def _module_or_script_exists(repo_relative: str) -> bool:
    """A ``-m`` target may resolve to ``<path>.py`` or a package's
    ``<path>/__main__.py``; a direct script target is checked as-is.
    """
    as_file = REPO_ROOT / f'{repo_relative}.py'
    as_package_main = REPO_ROOT / repo_relative / '__main__.py'
    as_literal = REPO_ROOT / repo_relative
    return as_file.is_file() or as_package_main.is_file() or as_literal.is_file()


def test_command_script_and_module_paths_exist_on_disk() -> None:
    services = _services()
    missing: list[str] = []
    checked = 0
    for name, spec in services.items():
        for target in _repo_relative_command_targets(spec.get('command')):
            checked += 1
            if not _module_or_script_exists(target):
                missing.append(f'{name}: {target!r}')
    assert checked > 0, 'expected at least one python/-m command in docker-compose.yml'
    assert not missing, 'command targets that do not exist on disk:\n' + '\n'.join(missing)


def test_curation_worker_services_carry_curation_profile() -> None:
    services = _services()
    missing_profile: list[str] = []
    for name in _CURATION_WORKER_SERVICES:
        assert name in services, f'expected curation worker service {name!r} in docker-compose.yml'
        profiles = services[name].get('profiles') or []
        if 'curation' not in profiles:
            missing_profile.append(name)
    assert not missing_profile, (
        f'curation worker services missing profiles: [curation]: {missing_profile}'
    )


def test_default_compose_up_service_set_is_unchanged() -> None:
    """Nothing carrying `profiles: [curation]` starts on a bare `up`."""
    services = _services()
    default_services = {name for name, spec in services.items() if not spec.get('profiles')}
    for name in _CURATION_WORKER_SERVICES:
        assert name not in default_services, (
            f'{name} has no profiles set — it would start on a bare `docker compose up`'
        )


def test_monitoring_services_carry_monitoring_profile() -> None:
    services = _services()
    missing_profile: list[str] = []
    for name in _MONITORING_SERVICES:
        assert name in services, f'expected monitoring service {name!r} in docker-compose.yml'
        profiles = services[name].get('profiles') or []
        if 'monitoring' not in profiles:
            missing_profile.append(name)
    assert not missing_profile, (
        f'monitoring services missing profiles: [monitoring]: {missing_profile}'
    )


def test_monitoring_does_not_start_on_a_bare_compose_up() -> None:
    services = _services()
    default_services = {name for name, spec in services.items() if not spec.get('profiles')}
    for name in _MONITORING_SERVICES:
        assert name not in default_services, (
            f'{name} has no profiles set — it would start on a bare `docker compose up`, '
            'mounting docker.sock (alloy) or reserving all GPUs (dcgm-exporter) by surprise'
        )
    # the database and the queue are core and must still start by default.
    assert {'postgres', 'valkey'} <= default_services


# =============================================================================
# S-2 — heartbeat-based worker healthchecks (worker_liveness.py) replace
# `pgrep -f <module>`, which can't see a deadlocked-but-alive event loop.
# =============================================================================

# name passed to `python -m src.services.curation.worker_liveness check <name>`
# for each service, matching the names each worker's heartbeat_loop()/
# write_heartbeat() call uses.
_WORKER_LIVENESS_NAMES = {
    'curation-detection-worker': 'detection_worker',
    'curation-vlm-worker': 'vlm_worker',
}


def test_curation_worker_healthchecks_use_liveness() -> None:
    services = _services()
    bad: list[str] = []
    for name, liveness_name in _WORKER_LIVENESS_NAMES.items():
        assert name in services, f'expected service {name!r} in docker-compose.yml'
        test = (services[name].get('healthcheck') or {}).get('test')
        test_str = ' '.join(test) if isinstance(test, list) else str(test or '')
        if 'worker_liveness' not in test_str or liveness_name not in test_str:
            bad.append(f'{name}: {test_str!r}')
    assert not bad, 'expected worker_liveness-based healthchecks:\n' + '\n'.join(bad)


# Workers whose depends_on already names api directly (main compose
# doesn't have every curation worker depend on api — e.g.
# curation-detection-worker depends on triton-server, and
# curation-auto-label-worker only on the stores, both by design, since
# they're triggered via files, not a direct HTTP call at startup).
_WORKERS_DEPENDING_ON_API = ('curation-vlm-worker', 'curation-assist-loop-worker')


def test_curation_workers_depend_on_healthy_api() -> None:
    """S-7: workers that depend on `api` wait for it to report healthy,
    not merely started."""
    services = _services()
    bad: list[str] = []
    for name in _WORKERS_DEPENDING_ON_API:
        depends_on = services[name].get('depends_on')
        if not isinstance(depends_on, dict) or 'api' not in depends_on:
            bad.append(name)
            continue
        condition = (depends_on.get('api') or {}).get('condition')
        if condition != 'service_healthy':
            bad.append(name)
    assert not bad, f'expected depends_on.api.condition == service_healthy: {bad}'


def test_api_waits_for_a_healthy_database() -> None:
    """The API's start probes the database once; it must not boot before it is healthy."""
    depends_on = _services()['api-py'].get('depends_on')
    assert isinstance(depends_on, dict), depends_on
    assert (depends_on.get('postgres') or {}).get('condition') == 'service_healthy'


def test_api_has_a_healthcheck() -> None:
    """A `service_healthy` dependency on api is meaningless without one."""
    services = _services()
    assert services['api'].get('healthcheck'), 'api needs a healthcheck'
    assert services['api-py'].get('healthcheck'), 'api-py needs a healthcheck'


# Decision D6: a service others wait on has a health check, and the wait is on health.
# Compose docs: https://docs.docker.com/reference/compose-file/services/#depends_on
# (`service_healthy` needs a healthcheck; `service_completed_successfully` is for one-shot jobs).

# Services with no healthcheck: each is a one-shot job, a tool, or sits in an opt-in profile.
_WITHOUT_HEALTHCHECK = {
    'volumes-init': 'one-shot job; others wait for service_completed_successfully',
    'db-migrate': 'one-shot job; others wait for service_completed_successfully',
    'model-export': 'one-shot toolchain container run with `run --rm`; never started by `up`',
    'triton-sdk': 'benchmark client; never started by `up`, nothing waits on it',
    'curation-trainer': 'training profile job runner started on demand; nothing waits on it',
    'dcgm-exporter': 'monitoring profile exporter; nothing waits on it',
    'valkey-exporter': 'monitoring profile exporter; nothing waits on it',
    'node-exporter': 'monitoring profile exporter; prometheus starts after it (see the edge list)',
    'prometheus': 'monitoring profile; grafana starts after it (see the edge list)',
    'grafana': 'monitoring profile; the last service of its chain, nothing waits on it',
    'loki': 'monitoring profile; grafana and alloy start after it (see the edge list)',
    'alloy': 'monitoring profile; nothing waits on it',
}

# depends_on edges (dependent, target) that still break the rule. docker-compose.yml is outside
# lane P2's files, so the fix goes to the lane that owns it; the list only shrinks.
_UNGATED_EDGES = {
    ('frame-engine', 'triton-server'): 'waits for service_started on a service with a healthcheck',
    ('frame-engine', 'api-py'): 'waits for service_started on a service with a healthcheck',
    ('cropwright', 'api'): 'waits for service_started on a service with a healthcheck',
    ('prometheus', 'triton-server'): 'waits for service_started on a service with a healthcheck',
    ('prometheus', 'node-exporter'): 'waits on a service without a healthcheck',
    ('grafana', 'prometheus'): 'waits on a service without a healthcheck',
    ('grafana', 'loki'): 'waits on a service without a healthcheck',
    ('alloy', 'loki'): 'waits on a service without a healthcheck',
}


def _depends_on_edges(services: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(dependent, target, condition) for every depends_on entry, short and long form."""
    edges: list[tuple[str, str, str]] = []
    for name, spec in services.items():
        depends_on = spec.get('depends_on') or {}
        if isinstance(depends_on, list):
            depends_on = {target: {} for target in depends_on}
        edges.extend(
            (name, target, (cfg or {}).get('condition', 'service_started'))
            for target, cfg in depends_on.items()
        )
    return edges


def _gate_problems(services: dict[str, Any]) -> list[tuple[str, str]]:
    """Edges whose target has a healthcheck but is not waited on for health, or has none and is
    not a one-shot job waited on for completion."""
    problems: list[tuple[str, str]] = []
    for name, target, condition in _depends_on_edges(services):
        if services[target].get('healthcheck'):
            ok = condition == 'service_healthy'
        else:
            ok = condition == 'service_completed_successfully'
        if not ok:
            problems.append((name, target))
    return problems


def test_every_service_others_wait_on_has_a_healthcheck_and_is_waited_on_for_health() -> None:
    problems = _gate_problems(_services())
    new = [edge for edge in problems if edge not in _UNGATED_EDGES]
    assert not new, f'depends_on edges that break D6 and are not on the list: {new}'
    fixed = [edge for edge in _UNGATED_EDGES if edge not in problems]
    assert not fixed, f'edges on the list that no longer break D6; remove them: {fixed}'


def test_the_gate_rule_sees_each_kind_of_broken_edge() -> None:
    services = {
        'db': {'healthcheck': {'test': ['CMD', 'true']}},
        'job': {},
        'tool': {},
        'a': {'depends_on': {'db': {'condition': 'service_started'}}},
        'b': {'depends_on': ['db']},
        'c': {'depends_on': {'tool': {'condition': 'service_started'}}},
        'd': {'depends_on': {'job': {'condition': 'service_completed_successfully'}}},
        'e': {'depends_on': {'db': {'condition': 'service_healthy'}}},
    }
    assert sorted(_gate_problems(services)) == [('a', 'db'), ('b', 'db'), ('c', 'tool')]


def test_a_service_without_a_healthcheck_is_on_the_written_list() -> None:
    services = _services()
    bare = {name for name, spec in services.items() if not spec.get('healthcheck')}
    assert sorted(bare - set(_WITHOUT_HEALTHCHECK)) == [], 'add a healthcheck or a listed reason'
    assert sorted(set(_WITHOUT_HEALTHCHECK) - bare) == [], 'listed services that now have one'


def test_curation_mlflow_has_a_healthcheck() -> None:
    services = _services()
    assert services['curation-mlflow'].get('healthcheck'), 'curation-mlflow needs a healthcheck'


def test_evaluator_is_on_demand_not_in_the_curation_profile() -> None:
    """It reserves a GPU and has no restart policy, so `--profile curation up -d` must skip it (#285)."""
    profiles = _services()['curation-evaluator'].get('profiles') or []
    assert profiles == ['evaluator']


def test_model_export_services_are_opt_in() -> None:
    """The export image (~15 GB) never starts on a bare `up`: model-export is the one-shot
    toolchain container (`run --rm`, profile setup); model-export-worker is the
    `gpu_export` queue consumer behind /models/upload and /models/{name}/export."""
    services = _services()
    one_shot, worker = services['model-export'], services['model-export-worker']
    assert one_shot['profiles'] == ['setup']
    assert worker['profiles'] == ['export']
    assert one_shot['restart'] == 'no'
    assert not one_shot.get('ports')
    assert not worker.get('ports')
    assert one_shot['image'] == worker['image']
    assert not any(str(v).endswith(':/jobs') for v in worker['volumes'])
    assert worker['command'].split()[:3] == ['celery', '-A', 'export.export_tasks']
    assert '-Q gpu_export' in worker['command']
    assert 'healthcheck' in worker
