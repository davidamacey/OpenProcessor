"""The home layout (``docker-compose.home.yml``): two merged Celery workers, every queue read once.

Docs: https://docs.docker.com/compose/how-tos/profiles/ (the replaced workers move into a profile),
https://docs.docker.com/reference/compose-file/merge/ (``!override``),
https://docs.docker.com/reference/compose-file/deploy/#resources (limits and reservations),
https://docs.celeryq.dev/en/stable/userguide/workers.html (``-Q``, ``--hostname``, prefetch),
https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html (``-B`` is not for production, so the
beat stays ``jobs-beat``). Static ``docker compose config`` renders; nothing is started.

The standard layout is the base file alone and must stay as it was: the last group of tests holds it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, render
from compose.test_consumers_after_b2 import consumers
from src.config import footprint as fp
from src.config.queue import QUEUE_PROFILE, TaskQueues
from src.db.engine import CHILD_POOL_SIZE


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')

BASE = 'docker-compose.yml'
HOME = 'docker-compose.home.yml'
COMPOSE_FILES_SH = REPO_ROOT / 'scripts' / 'lib' / 'compose_files.sh'
GIB = 1024**3

# The one-queue workers the home overlay replaces, and the merged worker that now consumes for each.
REPLACED = {
    'jobs-worker': 'worker',
    'library-worker': 'worker',
    'library-scan-worker': 'worker',
    'open-vocab-worker': 'worker',
    'media-analyse-worker': 'worker',
    'media-transcode-worker': 'worker',
    'backup-worker': 'worker',
    'cluster-worker': 'worker',
    'curation-auto-label-worker': 'worker',
    'curation-assist-loop-worker': 'worker',
    'interactive-worker': 'worker-fast',
    'periodic-worker': 'worker-fast',
    'media-remux-worker': 'worker-fast',
}
# Tier profile sets an install may enable (the core tier has no profile).
TIERS = {
    'core': (),
    'curation': ('curation',),
    'all-gpu-tiers': ('curation', 'training', 'export', 'render'),
}
# Queues that have a consumer outside the merged workers: their own images or GPU services.
OWN_SERVICE = {
    TaskQueues.GPU_PROBE: 'curation-probe-worker',
    TaskQueues.GPU_TRAIN: 'curation-trainer',
    TaskQueues.GPU_EXPORT: 'model-export-worker',
    TaskQueues.MEDIA_RENDER: 'library-render',
}


def _footprint_env(name: str) -> dict[str, str]:
    """The settings the installer writes to ``.env`` for a footprint (cells that name a compose variable)."""
    keys = [
        k for k in fp.TABLE if k.startswith(('OP_HOME_', 'OP_PG_', 'OP_VALKEY_', 'OP_STOP_GRACE'))
    ]
    return {k: v for k in keys if (v := fp.value(name, k))}


def _curation_queues(tmp_path_factory: pytest.TempPathFactory, profiles: tuple[str, ...]) -> str:
    """What ``compose_file_args`` exports for ``COMPOSE_PROFILES``: the function the CLI and installer call."""
    install = tmp_path_factory.mktemp('install')
    (install / '.env').write_text(f'OP_FOOTPRINT=tiny\nCOMPOSE_PROFILES={",".join(profiles)}\n')
    done = subprocess.run(
        ['bash', '-c', f'source "{COMPOSE_FILES_SH}"; compose_home_curation_queues "{install}"'],
        check=True,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=60,
    )
    return done.stdout.strip()


@pytest.fixture(scope='module')
def home_env(tmp_path_factory: pytest.TempPathFactory):
    def build(tier: str, footprint: str = 'tiny') -> dict[str, str]:
        env = _footprint_env(footprint)
        queues = _curation_queues(tmp_path_factory, TIERS[tier])
        if queues:
            env['OP_HOME_CURATION_QUEUES'] = queues
        return env

    return build


def _home(env: dict[str, str], profiles: tuple[str, ...]) -> dict[str, Any]:
    return render(env, BASE, HOME, profiles=profiles)


# --- every queue has exactly one consumer -------------------------------------------------------


@pytest.mark.parametrize('tier', sorted(TIERS))
def test_every_queue_of_the_core_and_enabled_tiers_has_exactly_one_consumer(
    tier: str, home_env
) -> None:
    services = _home(home_env(tier), TIERS[tier])
    found = consumers(services)
    enabled = {'core', *TIERS[tier]}
    wanted = [q for q in TaskQueues.ALL if QUEUE_PROFILE[q] in enabled]
    assert wanted, 'the core queues at least'
    assert {q: sorted(found.get(q, ())) for q in wanted if q not in OWN_SERVICE} == {
        q: [REPLACED_HOME[q]] for q in wanted if q not in OWN_SERVICE
    }
    for queue in wanted:
        if queue in OWN_SERVICE:
            assert sorted(found.get(queue, ())) == [OWN_SERVICE[queue]], queue
    assert set(found) <= set(TaskQueues.ALL)


# Which merged worker reads which queue (docs/design/deployment_profiles_plan.md section 5.2).
REPLACED_HOME = {
    TaskQueues.JOBS: 'worker',
    TaskQueues.LIBRARY: 'worker',
    TaskQueues.LIBRARY_SCAN: 'worker',
    TaskQueues.OPEN_VOCAB: 'worker',
    TaskQueues.MEDIA_ANALYSE: 'worker',
    TaskQueues.MEDIA_TRANSCODE: 'worker',
    TaskQueues.BACKUP: 'worker',
    TaskQueues.CLUSTER: 'worker',
    TaskQueues.AUTOLABEL: 'worker',
    TaskQueues.ASSIST_LOOP: 'worker',
    TaskQueues.INTERACTIVE: 'worker-fast',
    TaskQueues.PERIODIC: 'worker-fast',
    TaskQueues.MEDIA_REMUX: 'worker-fast',
}


@pytest.mark.parametrize('tier', sorted(TIERS))
def test_the_evaluator_and_overlay_profiles_have_no_consumer(tier: str, home_env) -> None:
    found = consumers(_home(home_env(tier), TIERS[tier]))
    for queue, profile in QUEUE_PROFILE.items():
        if profile in {'evaluator', 'overlay'}:
            assert queue not in found, queue


def test_the_curation_queues_follow_the_curation_tier_only(home_env) -> None:
    core = consumers(_home(home_env('core'), ()))
    assert not {TaskQueues.CLUSTER, TaskQueues.AUTOLABEL, TaskQueues.ASSIST_LOOP} & set(core)
    curated = consumers(_home(home_env('curation'), ('curation',)))
    for queue in (TaskQueues.CLUSTER, TaskQueues.AUTOLABEL, TaskQueues.ASSIST_LOOP):
        assert curated[queue] == {'worker'}


def test_the_replaced_workers_wait_in_the_split_workers_profile(home_env) -> None:
    started = _home(home_env('all-gpu-tiers'), TIERS['all-gpu-tiers'])
    assert not set(REPLACED) & set(started)
    split = _home(home_env('core'), ('split-workers',))
    assert set(REPLACED) <= set(split)
    # An explicitly named service still runs: the backup CLI starts `backup-worker` for a restore.
    assert all(split[name]['image'] == split['worker']['image'] for name in REPLACED)


def test_the_home_stack_is_about_ten_containers(home_env) -> None:
    services = _home(home_env('core'), ('cropwright',))
    always_on = {
        n
        for n, s in services.items()
        if n not in {'volumes-init', 'db-migrate', 'backup-verify-db'}
    }
    assert always_on == {
        'postgres',
        'valkey',
        'triton-server',
        'frame-engine',
        'api',
        'api-py',
        'worker',
        'worker-fast',
        'jobs-beat',
        'phone-upload',
        'cropwright',
    }


# --- the merged workers hold what the ones they replace held ------------------------------------


def _mounts(service: dict[str, Any]) -> list[dict[str, Any]]:
    return service.get('volumes') or []


def _covering(mounts: list[dict[str, Any]], old: dict[str, Any]) -> dict[str, Any] | None:
    """The mount of ``mounts`` that gives the container what ``old`` gave it: the same target, or a mount of
    the same volume over a parent folder."""
    for new in mounts:
        same_folder = new['target'] == old['target']
        parent = old['target'].startswith(new['target'].rstrip('/') + '/') and (
            new['source'] == old['source'] and not new.get('volume', {}).get('subpath')
        )
        if same_folder or parent:
            return new
    return None


@pytest.mark.parametrize('old_name', sorted(REPLACED))
def test_a_merged_worker_carries_every_setting_and_mount_of_the_worker_it_replaces(
    old_name: str, home_env
) -> None:
    services = render(home_env('all-gpu-tiers'), BASE, HOME, profiles=None)
    old, new = services[old_name], services[REPLACED[old_name]]
    missing_env = {k: v for k, v in old['environment'].items() if new['environment'].get(k) != v}
    assert not missing_env, missing_env
    for mount in _mounts(old):
        found = _covering(_mounts(new), mount)
        assert found is not None, f'{old_name} mounted {mount["target"]} and {new["name"]} does not'
        assert found['source'] == mount['source'] or mount['target'] != found['target']
        if not mount.get('read_only'):
            assert not found.get('read_only'), f'{mount["target"]} was writable on {old_name}'
    assert set(old.get('tmpfs') or []) <= set(new.get('tmpfs') or [])
    assert set(old.get('extra_hosts') or {}) <= set(new.get('extra_hosts') or {})
    assert old['cap_drop'] == new['cap_drop'] == ['ALL']
    assert 'no-new-privileges:true' in new['security_opt']
    # A worker that held a card (the two media workers) keeps it.
    old_cards = _devices(old)
    assert old_cards <= _devices(new), old_name
    assert _grace(old) <= _grace(new), old_name


def _devices(service: dict[str, Any]) -> set[tuple[str, tuple[str, ...]]]:
    reserved = service.get('deploy', {}).get('resources', {}).get('reservations', {})
    return {(d['driver'], tuple(d['device_ids'])) for d in reserved.get('devices', [])}


def _grace(service: dict[str, Any]) -> float:
    text = service.get('stop_grace_period', '10s')
    return sum(
        int(n) * {'h': 3600, 'm': 60, 's': 1}[u] for n, u in re.findall(r'(\d+)([hms])', text)
    )


# --- how the two workers are started ------------------------------------------------------------


@pytest.mark.parametrize('name', ['worker', 'worker-fast'])
def test_a_merged_worker_is_started_for_long_tasks_and_a_clean_stop(name: str, home_env) -> None:
    svc = _home(home_env('core'), ())[name]
    command = svc['command']
    assert command[:4] == ['celery', '-A', 'src.tasks.app', 'worker']
    assert '-B' not in command, 'the beat stays jobs-beat (Celery advises against -B in production)'
    assert '--prefetch-multiplier=1' in command
    assert '-E' in command
    assert svc['environment']['REMAP_SIGTERM'] == 'SIGQUIT'
    assert svc['init'] is True
    assert svc['restart'] == 'unless-stopped'
    assert svc['cap_drop'] == ['ALL']
    assert 'no-new-privileges:true' in svc['security_opt']


@pytest.mark.parametrize('name', ['worker', 'worker-fast'])
def test_the_healthcheck_node_is_the_hostname_the_worker_runs_under(name: str, home_env) -> None:
    svc = _home(home_env('core'), ())[name]
    command = svc['command']
    node = command[command.index('--hostname') + 1]
    assert node == f'{name}@%h'
    probe = svc['healthcheck']['test']
    assert probe[:3] == ['CMD', 'python', '/app/scripts/healthcheck/celery_pool_healthcheck.py']
    assert probe[-1] == node.split('@', 1)[0]
    assert svc['healthcheck']['timeout'] == '15s'


def test_the_bulk_worker_stops_in_the_longest_grace_of_its_members(home_env) -> None:
    services = render(home_env('all-gpu-tiers'), BASE, HOME, profiles=None)
    longest = max(_grace(services[n]) for n, w in REPLACED.items() if w == 'worker')
    assert _grace(services['worker']) == longest == 210
    fast = max(_grace(services[n]) for n, w in REPLACED.items() if w == 'worker-fast')
    assert _grace(services['worker-fast']) == fast == 60


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_the_concurrency_and_recycling_come_from_the_footprint_table(
    footprint: str, home_env
) -> None:
    services = _home(home_env('core', footprint), ())
    bulk, fast = services['worker']['command'], services['worker-fast']['command']
    assert f'--concurrency={fp.value(footprint, "OP_HOME_BULK_CONCURRENCY")}' in bulk
    assert f'--concurrency={fp.value(footprint, "OP_HOME_FAST_CONCURRENCY")}' in fast
    limit = fp.value(footprint, 'OP_HOME_MAX_MEMORY_PER_CHILD_KB')
    assert f'--max-memory-per-child={limit}' in bulk
    assert '--max-tasks-per-child=20' in bulk
    assert '--max-tasks-per-child=200' in fast
    assert _grace(services['worker']) == int(fp.value(footprint, 'OP_STOP_GRACE_HOME'))


def test_the_merged_workers_reach_the_media_card_with_the_video_capability(home_env) -> None:
    services = _home(home_env('core'), ())
    for name in ('worker', 'worker-fast'):
        svc = services[name]
        assert svc['environment']['NVIDIA_DRIVER_CAPABILITIES'] == 'compute,video,utility'
        assert _devices(svc) == {('nvidia', ('0',))}
        assert svc['environment']['CUDA_CACHE_PATH'] == '/home/appuser/.nv/ComputeCache'
        assert any(m['source'] == 'openprocessor-cuda-cache' for m in _mounts(svc))


def test_the_merged_workers_run_the_one_worker_image_that_carries_ffmpeg(home_env) -> None:
    services = _home(home_env('core'), ())
    base_image = render({}, BASE, profiles=())['api-py']['image']
    assert services['worker']['image'] == services['worker-fast']['image'] == base_image
    assert 'openprocessor-media' not in base_image


# --- limits and reservations --------------------------------------------------------------------


def _limit(svc: dict[str, Any]) -> int | None:
    value = svc.get('deploy', {}).get('resources', {}).get('limits', {}).get('memory')
    return None if value is None else int(value)


def _reservation(svc: dict[str, Any]) -> int | None:
    value = svc.get('deploy', {}).get('resources', {}).get('reservations', {}).get('memory')
    return None if value is None else int(value)


LIMITED = ('postgres', 'valkey', 'api', 'api-py', 'worker', 'worker-fast', 'jobs-beat')


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_the_python_containers_the_front_and_the_data_stores_have_a_memory_limit(
    footprint: str, home_env
) -> None:
    services = _home(home_env('core', footprint), ('cropwright',))
    for name in (*LIMITED, 'cropwright', 'phone-upload'):
        assert _limit(services[name]), f'{name} has no memory limit under the {footprint} footprint'
    # Triton and the frame engine pin host memory unpredictably: a reservation, never a limit.
    for name in ('triton-server', 'frame-engine'):
        assert _limit(services[name]) is None, name
        assert _reservation(services[name]), name


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_the_home_reservations_are_smaller_than_the_standard_layouts(
    footprint: str, home_env
) -> None:
    standard = render({}, BASE, profiles=())
    home = _home(home_env('core', footprint), ())
    for name in ('triton-server', 'frame-engine'):
        smaller, larger = _reservation(home[name]), _reservation(standard[name])
        assert smaller is not None
        assert larger is not None
        assert smaller < larger, name
    # The card reservation stays: the overlay only lowers the host-memory part.
    assert _devices(home['triton-server']) == _devices(standard['triton-server'])


def test_the_tiny_footprint_fits_a_host_of_eight_gib(home_env) -> None:
    """Limits of the capped containers plus the reservations of the two model servers, against the 8 GB of
    Docker memory the `tiny` footprint is for (plan section 5.5: about 7.0 GiB)."""
    services = _home(home_env('core', 'tiny'), ('cropwright',))
    capped = sum(_limit(services[n]) or 0 for n in (*LIMITED, 'cropwright', 'phone-upload'))
    reserved = sum(_reservation(services[n]) or 0 for n in ('triton-server', 'frame-engine'))
    assert (capped + reserved) / GIB <= 7.5


# --- the database connections -------------------------------------------------------------------

RESERVED_CONNECTIONS = 13  # maintenance (10) plus superuser_reserved_connections (3)
BEAT_CONNECTIONS = 2
MIGRATE_CONNECTIONS = 2
STREAM_WORKERS = ('curation-detection-worker', 'curation-vlm-worker')
STREAM_WORKER_CONNECTIONS = 2
PLANNED_GPU_CHILDREN = (
    4  # the trainer image's worker starts from its ENTRYPOINT, not a compose command
)


def _connections(
    footprint: str, services: dict[str, Any], profiles: tuple[str, ...]
) -> tuple[int, int]:
    """(connections the stack may hold, connections the server allows for the application)."""
    workers = int(
        fp.value(footprint, 'API_WORKERS_CAP')
    )  # min(nproc, cap): the cap is the worst case
    total = int(fp.value(footprint, 'OP_DB_API_CONNECTIONS_TOTAL'))
    assert workers <= total
    children = 0
    for service in services.values():
        command = ' '.join(str(c) for c in service.get('command') or [])
        if 'celery' in command and ' worker ' in f' {command} ':
            match = re.search(r'(?:--concurrency[= ]|-c )(\d+)', command)
            children += int(match.group(1)) if match else 0
    if {'training', 'evaluator'} & set(profiles):
        children += PLANNED_GPU_CHILDREN
    streams = len([n for n in STREAM_WORKERS if n in services]) * STREAM_WORKER_CONNECTIONS
    used = (
        total  # every API process's requests share the total
        + workers  # one poll connection each
        + children * (CHILD_POOL_SIZE + 2)
        + BEAT_CONNECTIONS
        + streams
        + MIGRATE_CONNECTIONS
    )
    return used, int(fp.value(footprint, 'OP_PG_MAX_CONNECTIONS')) - RESERVED_CONNECTIONS


@pytest.mark.parametrize(
    ('footprint', 'tier'),
    [
        ('tiny', 'core'),
        ('tiny', 'curation'),
        ('small', 'core'),
        ('small', 'curation'),
        ('small', 'all-gpu-tiers'),
    ],
)
def test_the_connection_total_stays_under_the_servers_limit(
    footprint: str, tier: str, home_env
) -> None:
    services = _home(home_env(tier, footprint), TIERS[tier])
    used, allowed = _connections(footprint, services, TIERS[tier])
    assert used <= allowed, f'{footprint}/{tier}: {used} connections against {allowed}'


def test_a_footprint_whose_workers_outgrow_max_connections_is_caught(home_env) -> None:
    """The check fails when it should: the `tiny` stack against a small `max_connections`."""
    services = _home(home_env('core', 'tiny'), ())
    used, _ = _connections('tiny', services, ())
    assert used > 30 - RESERVED_CONNECTIONS


# --- the standard layout is unchanged -----------------------------------------------------------


def test_the_base_file_alone_is_still_one_container_per_queue() -> None:
    services = render({}, BASE, profiles=())
    assert 'worker' not in services
    assert 'worker-fast' not in services
    assert set(REPLACED) - {
        'cluster-worker',
        'curation-auto-label-worker',
        'curation-assist-loop-worker',
    } <= set(services)
    found = consumers(services)
    for queue in (
        TaskQueues.JOBS,
        TaskQueues.INTERACTIVE,
        TaskQueues.MEDIA_REMUX,
        TaskQueues.BACKUP,
    ):
        assert len(found[queue]) == 1
    assert _limit(services['api-py']) is None
    assert _reservation(services['triton-server']) == 4 * GIB
