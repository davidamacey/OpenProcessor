"""The home layout (``deploy/compose/docker-compose.home.yml``): one combined ``api`` container, every queue read once.

Docs: https://docs.docker.com/compose/how-tos/profiles/ (the members' old services move into profiles),
https://docs.docker.com/reference/compose-file/merge/ (``!override``, ``!reset``),
https://docs.docker.com/reference/compose-file/services/ (``entrypoint``, ``init``, ``tmpfs``,
``read_only``, ``stop_grace_period``),
https://docs.docker.com/reference/compose-file/deploy/#resources (limits and reservations),
https://docs.docker.com/engine/storage/tmpfs/ (a tmpfs is ``noexec`` unless ``exec`` is given),
https://docs.celeryq.dev/en/stable/userguide/workers.html (``-Q``). Static ``docker compose config``
renders; nothing is started.

The scale layout is the base file alone and must stay as it was: the last group of tests holds it.
Plan: docs/design/v080_rust/07_deployment_layouts_plan.md (sections 2, 3 and 5, lane L2).
"""

from __future__ import annotations

import re
import shutil
from typing import TYPE_CHECKING, Any

import pytest

from compose._helpers import render
from compose._members import queues as member_queues
from compose.test_consumers_after_b2 import consumers
from src.config import footprint as fp
from src.config.model_repo import DEFAULT_MODEL_REPO
from src.config.queue import QUEUE_PROFILE, TaskQueues
from src.db.engine import CHILD_POOL_SIZE


if TYPE_CHECKING:
    from collections.abc import Mapping


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')

BASE = 'docker-compose.yml'
HOME = 'deploy/compose/docker-compose.home.yml'
GIB = 1024**3

# The Celery members of the combined `api` and the queues each consumes (plan section 3.1), read from
# their run scripts in docker/app/s6-rc.d: the `-Q` list, and the queues a script adds when the curation
# tier is on.
CORE_MEMBER_QUEUES = {member: member_queues(member)[0] for member in ('worker', 'worker-fast')}
CURATION_MEMBER_QUEUES = {'worker': member_queues('worker')[1]}

# The services the combined `api` replaces, split by where each now lives.
SPLIT_APP = ('api-py', 'jobs-beat', 'curation-detection-worker', 'curation-vlm-worker')
SPLIT_WORKERS = (
    'jobs-worker',
    'interactive-worker',
    'periodic-worker',
    'open-vocab-worker',
    'library-worker',
    'library-scan-worker',
    'media-analyse-worker',
    'media-remux-worker',
    'media-transcode-worker',
    'cluster-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
)

# Tier profile sets an install may enable (the core tier has no profile).
TIERS = {
    'core': (),
    'curation': ('curation',),
    'all-gpu-tiers': ('curation', 'training', 'export', 'render'),
}
# Queues consumed by a service of their own, not by a member of `api`.
OWN_SERVICE = {
    TaskQueues.BACKUP: 'backup-worker',
    TaskQueues.GPU_PROBE: 'curation-probe-worker',
    TaskQueues.GPU_TRAIN: 'curation-trainer',
    TaskQueues.GPU_EXPORT: 'model-export-worker',
    TaskQueues.MEDIA_RENDER: 'library-render',
}


def _footprint_env(name: str) -> dict[str, str]:
    """The settings the installer writes to ``.env`` for a footprint (cells that name a compose variable)."""
    keys = [k for k in fp.TABLE if k.startswith(('OP_HOME_', 'OP_PG_', 'OP_VALKEY_'))]
    return {k: v for k in keys if (v := fp.value(name, k))}


def _env(tier: str, footprint: str = 'tiny') -> dict[str, str]:
    """What ``compose_file_args`` exports for a tier: ``OP_HOME_CURATION`` is set with the curation tier."""
    env = _footprint_env(footprint)
    if 'curation' in TIERS[tier]:
        env['OP_HOME_CURATION'] = '1'
    return env


def _home(tier: str, footprint: str = 'tiny') -> dict[str, Any]:
    return render(_env(tier, footprint), BASE, HOME, profiles=TIERS[tier])


def _all_home(tier: str = 'all-gpu-tiers', footprint: str = 'tiny') -> dict[str, Any]:
    return render(_env(tier, footprint), BASE, HOME, profiles=None)


def _member_consumers(tier: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    tables: list[Mapping[str, tuple[str, ...]]] = [CORE_MEMBER_QUEUES]
    if 'curation' in TIERS[tier]:
        tables.append(CURATION_MEMBER_QUEUES)
    for table in tables:
        for member, queues in table.items():
            for queue in queues:
                found.setdefault(queue, set()).add(f'api:{member}')
    return found


# --- every queue has exactly one consumer -------------------------------------------------------


@pytest.mark.parametrize('tier', sorted(TIERS))
def test_every_queue_of_the_core_and_enabled_tiers_has_exactly_one_consumer(tier: str) -> None:
    found = {q: set(c) for q, c in consumers(_home(tier)).items()}
    for queue, members in _member_consumers(tier).items():
        found.setdefault(queue, set()).update(members)
    enabled = {'core', *TIERS[tier]}
    wanted = [q for q in TaskQueues.ALL if QUEUE_PROFILE[q] in enabled]
    assert wanted, 'the core queues at least'
    for queue in wanted:
        assert len(found.get(queue, ())) == 1, (queue, found.get(queue))
        if queue in OWN_SERVICE:
            assert found[queue] == {OWN_SERVICE[queue]}, queue
        else:
            assert next(iter(found[queue])).startswith('api:'), queue
    assert set(found) <= set(TaskQueues.ALL)


def test_the_backup_queue_is_read_by_its_own_container_and_by_no_member() -> None:
    members = {
        q
        for table in (CORE_MEMBER_QUEUES, CURATION_MEMBER_QUEUES)
        for qs in table.values()
        for q in qs
    }
    assert TaskQueues.BACKUP not in members
    found = consumers(_home('core'))
    assert found[TaskQueues.BACKUP] == {'backup-worker'}


@pytest.mark.parametrize('tier', sorted(TIERS))
def test_the_evaluator_and_overlay_profiles_have_no_consumer(tier: str) -> None:
    found = consumers(_home(tier))
    for queue, profile in QUEUE_PROFILE.items():
        if profile in {'evaluator', 'overlay'}:
            assert queue not in found, queue


def test_the_curation_queues_follow_the_curation_tier_only() -> None:
    curation = {TaskQueues.CLUSTER, TaskQueues.AUTOLABEL, TaskQueues.ASSIST_LOOP}
    assert not curation & set(_member_consumers('core'))
    assert curation <= set(_member_consumers('curation'))
    # The tier reaches the members through one variable, never through a queue list in this file.
    for tier in ('core', 'curation'):
        env = _home(tier)['api']['environment']
        assert env['OP_HOME_CURATION'] == ('1' if tier == 'curation' else '')


# --- the layout's services ----------------------------------------------------------------------


def test_the_members_old_services_wait_in_their_profiles() -> None:
    started = render(_env('all-gpu-tiers'), BASE, HOME, profiles=TIERS['all-gpu-tiers'])
    assert not set(SPLIT_APP) & set(started)
    assert not set(SPLIT_WORKERS) & set(started)
    # The two merged workers of the old home layout are gone, not moved.
    everything = _all_home()
    assert 'worker' not in everything
    assert 'worker-fast' not in everything
    split_app = render(_env('core'), BASE, HOME, profiles=('split-app',))
    assert set(SPLIT_APP) <= set(split_app)
    assert all(split_app[name]['profiles'] == ['split-app'] for name in SPLIT_APP)
    split_workers = render(_env('core'), BASE, HOME, profiles=('split-workers',))
    assert set(SPLIT_WORKERS) <= set(split_workers)
    assert all(split_workers[name]['profiles'] == ['split-workers'] for name in SPLIT_WORKERS)


def test_the_home_stack_is_eight_containers() -> None:
    # cropwright is in the default `cropwright` tier, which the installer always writes.
    services = render(_env('core'), BASE, HOME, profiles=('cropwright',))
    always_on = {n for n in services if n not in {'volumes-init', 'db-migrate'}}
    assert always_on == {
        'postgres',
        'valkey',
        'backup-verify-db',
        'frame-engine',
        'api',
        'backup-worker',
        'phone-upload',
        'cropwright',
    }


@pytest.mark.parametrize('tier', sorted(TIERS))
def test_no_started_service_depends_on_a_service_that_does_not_start(tier: str) -> None:
    """``docker compose config`` itself fails on a cycle; a dependency on an inactive profile would
    start nothing and leave the dependent waiting (or, with `required: false`, silently unsatisfied)."""
    services = _home(tier)
    missing = {
        name: sorted(set(service.get('depends_on') or {}) - set(services))
        for name, service in services.items()
        if set(service.get('depends_on') or {}) - set(services)
    }
    assert not missing, missing


def test_no_service_depends_on_a_member_the_combined_api_replaced() -> None:
    for name, service in _all_home().items():
        gone = {'api-py', 'jobs-beat', 'curation-detection-worker', 'curation-vlm-worker'}
        if name in gone:
            continue
        assert not gone & set(service.get('depends_on') or {}), name


def test_the_engine_and_the_combined_api_do_not_wait_for_each_other() -> None:
    services = _home('core')
    assert 'frame-engine' not in services['api']['depends_on']
    assert not {'api', 'api-py'} & set(services['frame-engine']['depends_on'])


# --- the combined container ---------------------------------------------------------------------


def test_the_combined_api_keeps_the_name_the_port_and_takes_the_alias_of_api_py() -> None:
    api = _home('core')['api']
    assert api['networks']['op_net']['aliases'] == ['op-api', 'api-py']
    assert [p['published'] for p in api['ports']] == ['4603']
    assert [p['target'] for p in api['ports']] == [8000]
    assert 'container_name' not in api


def test_the_combined_api_runs_the_main_image_under_s6_as_pid_one() -> None:
    api = _home('core')['api']
    base = render({}, BASE, profiles=())
    assert api['image'] == base['api-py']['image']
    assert api['image'] != base['api']['image']
    assert api['entrypoint'] == ['/init']
    # The base file's `command: ["api"]` would be handed to /init as the CMD.
    assert api.get('command') is None
    assert not api.get('init'), 'Docker init would take the place of s6-overlay as PID 1'
    assert not api.get('tty')
    assert not api.get('stdin_open')


def test_the_combined_api_image_follows_op_api_image() -> None:
    env = {**_env('core'), 'OP_API_IMAGE': 'registry.example/op:wave'}
    assert render(env, BASE, HOME, profiles=())['api']['image'] == 'registry.example/op:wave'


def test_the_combined_api_has_no_replicas() -> None:
    """``--scale api=N`` would start N beats and N copies of every worker behind an alias that
    balances nothing."""
    deploy = _home('core')['api']['deploy']
    assert 'replicas' not in deploy
    assert deploy.get('mode') in (None, 'replicated')


def test_the_combined_api_runs_s6_under_a_read_only_root_without_capabilities() -> None:
    api = _home('core')['api']
    assert api['read_only'] is True
    assert api['cap_drop'] == ['ALL']
    assert 'no-new-privileges:true' in api['security_opt']
    # /run is the one place s6-overlay writes: a tmpfs mounted `exec` (a tmpfs is noexec by default),
    # owned by appuser (1000) and mode 0755; /tmp is the front's ExifTool scratch.
    assert sorted(api['tmpfs']) == ['/run:exec,uid=1000,gid=1000,mode=0755', '/tmp']
    env = api['environment']
    assert env['S6_READ_ONLY_ROOT'] == '1'
    assert env['S6_BEHAVIOUR_IF_STAGE2_FAILS'] == '2'
    assert env['S6_KILL_GRACETIME'] == '5000'
    assert env['S6_LOGGING'] == '0'
    assert 'S6_SERVICES_GRACETIME' not in env, 'it applies only to /etc/services.d'


def test_the_combined_api_check_answers_what_its_dependents_need() -> None:
    check = _home('core')['api']['healthcheck']
    assert check['test'] == ['CMD', 'python', '/app/scripts/healthcheck/app_healthcheck.py']
    assert (check['interval'], check['timeout'], check['start_period'], check['retries']) == (
        '30s',
        '10s',
        '1m0s',
        5,
    )


def test_the_combined_api_logs_ten_files_of_twenty_megabytes() -> None:
    logging = _home('core')['api']['logging']
    assert logging['driver'] == 'json-file'
    assert logging['options'] == {'max-size': '20m', 'max-file': '10'}


def test_the_combined_api_keeps_the_settings_of_the_services_it_replaced() -> None:
    api = _home('core')['api']
    assert api['shm_size'] == str(8 * GIB)
    assert api['ulimits'] == {'memlock': -1, 'stack': 67108864}
    assert 'host.docker.internal=host-gateway' in api['extra_hosts']
    assert api['environment']['NVIDIA_DRIVER_CAPABILITIES'] == 'compute,video,utility'
    assert api['environment']['CUDA_CACHE_PATH'] == '/home/appuser/.nv/ComputeCache'
    assert any(m['source'] == 'openprocessor-cuda-cache' for m in _mounts(api))


def test_the_combined_api_reaches_the_one_card_by_one_device_id() -> None:
    api = _home('core')['api']
    assert _devices(api) == {('nvidia', ('0',))}
    env = {**_env('core'), 'API_GPU_ID': '2'}
    assert _devices(render(env, BASE, HOME, profiles=())['api']) == {('nvidia', ('2',))}


def test_the_combined_api_stops_in_the_time_its_members_need() -> None:
    from compose.test_graceful_shutdown_grace import longest_stop_chain_s

    api = _home('core')['api']
    assert _grace(api) == 260
    assert _grace(api) >= longest_stop_chain_s() + 5


# --- what the combined container mounts ---------------------------------------------------------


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


# The two stream workers mount different keys on one target in the base file; the combined container
# mounts their folder (plan section 3.4), and each run script names its own file in it.
SERVICE_KEY_TARGET = '/run/secrets/op_service_key'
SERVICE_KEY_TARGETS = {
    'curation-detection-worker': '/run/secrets/op_service_keys/detection-worker',
    'curation-vlm-worker': '/run/secrets/op_service_keys/vlm-worker',
}


@pytest.mark.parametrize('old_name', [*SPLIT_APP, *SPLIT_WORKERS])
def test_the_combined_api_mounts_everything_the_service_it_replaces_mounted(old_name: str) -> None:
    services = _all_home()
    old, new = services[old_name], services['api']
    for mount in _mounts(old):
        if mount['target'] == SERVICE_KEY_TARGET:
            folder = SERVICE_KEY_TARGETS[old_name].rsplit('/', 1)[0]
            key = next(m for m in _mounts(new) if m['target'] == folder)
            assert (
                f'{key["source"]}/{SERVICE_KEY_TARGETS[old_name].rsplit("/", 1)[1]}'
                == mount['source']
            )
            continue
        covering = _covering(_mounts(new), mount)
        assert covering is not None, f'{old_name} mounted {mount["target"]} and api does not'
        if not mount.get('read_only'):
            assert not covering.get('read_only'), f'{mount["target"]} was writable on {old_name}'
    assert set(old.get('extra_hosts') or {}) <= set(new.get('extra_hosts') or {})
    assert _devices(old) <= _devices(new), old_name


def test_the_service_keys_are_one_folder_mount_with_a_file_per_worker() -> None:
    """A single-file bind mount pins the file the container started with; the key is written later by an atomic
    rename, so only a folder mount shows it to a restarted member (RR11: curation-vlm crash-looped on an empty key;
    https://github.com/moby/moby/issues/15793)."""
    mounts = _mounts(_home('core')['api'])
    assert SERVICE_KEY_TARGET not in {m['target'] for m in mounts}
    keys = [m for m in mounts if 'service_keys' in m['source']]
    folders = {t.rsplit('/', 1)[0] for t in SERVICE_KEY_TARGETS.values()}
    assert [m['target'] for m in keys] == sorted(folders)
    assert keys[0]['source'].endswith('/secrets/service_keys')
    assert keys[0].get('read_only')


NOT_IN_THE_COMBINED_CONTAINER = (
    '/run/secrets/op_pg/owner_password',
    '/run/secrets/op_pg/super_password',
    '/run/secrets/op_backup',
    '/backup/local',
    '/backup/nas',
    '/pgdata',
    '/install/.env',
    '/install/docker-compose.yml',
)


@pytest.mark.parametrize(('files', 'service'), [((BASE, HOME), 'api'), ((BASE,), 'api-py')])
def test_the_python_api_can_write_the_model_repository_it_reads(
    files: tuple[str, ...], service: str
) -> None:
    """RR11: the home layout's api read OP_MODEL_REPO=/models, a read-only mount (the periodic worker's), so the
    delete of a promoted model failed with EROFS (HTTP 500). The Python API writes the repository it reads."""
    svc = render(_env('core'), *files, profiles=TIERS['core'])[service]
    repo = (svc.get('environment') or {}).get('OP_MODEL_REPO') or str(DEFAULT_MODEL_REPO)
    mount = next((m for m in _mounts(svc) if m['target'] == repo), None)
    assert mount is not None, (
        f'{service} reads the model repository at {repo}, which nothing mounts'
    )
    assert not mount.get('read_only'), (
        f'{service} reads the model repository at {repo}, mounted read-only'
    )


def test_the_combined_api_mounts_no_owner_superuser_or_backup_secret() -> None:
    api = _home('core')['api']
    targets = {m['target'] for m in _mounts(api)}
    assert not targets & set(NOT_IN_THE_COMBINED_CONTAINER)
    sources = ' '.join(m['source'] for m in _mounts(api))
    for name in ('owner_password', 'super_password', '/secrets/backup'):
        assert name not in sources, name
    env = api['environment']
    for key in env:
        assert not re.search(r'OWNER|SUPER|BACKUP|DIRECT_HOST', key), key


def test_the_combined_api_mounts_the_apps_secrets() -> None:
    targets = {m['target'] for m in _mounts(_home('core')['api'])}
    assert {
        '/run/secrets/op_pg/app_password',
        '/run/secrets/op_pg/vector_password',
        '/run/secrets/op_valkey/password',
        '/run/secrets/op_s3',
        '/run/secrets/op_library',
        '/run/secrets/op_vlm',
        '/run/secrets/op_transcribe',
        '/run/secrets/op_smtp',
    } <= targets


def test_the_combined_api_opens_the_database_as_the_app_and_vector_roles_only() -> None:
    env = _home('core')['api']['environment']
    roles = {k for k in env if k.startswith('OP_DB_') and k.endswith('_PASSWORD_FILE')}
    assert roles == {'OP_DB_APP_PASSWORD_FILE', 'OP_DB_VECTOR_PASSWORD_FILE'}


def test_the_combined_api_reads_the_sources_at_both_targets() -> None:
    """The front reads the folder at /data/keys/source_root, the Python members at /data/source; the
    generated source-roots overlay adds each extra root to every service that mounts either."""
    targets = {m['target'] for m in _mounts(_home('core')['api'])}
    assert {'/data/source', '/data/keys/source_root', '/data/keys/project_state'} <= targets


def test_backup_worker_keeps_the_owner_superuser_and_backup_secrets() -> None:
    backup = _home('core')['backup-worker']
    targets = {m['target'] for m in _mounts(backup)}
    assert {
        '/run/secrets/op_pg/owner_password',
        '/run/secrets/op_pg/super_password',
        '/run/secrets/op_backup',
        '/backup/local',
        '/pgdata',
        '/install/.env',
        '/install/docker-compose.yml',
    } <= targets
    assert 'profiles' not in backup, 'the backup runner is an always-on container of this layout'
    assert backup['cap_drop'] == ['ALL']


# --- limits and reservations --------------------------------------------------------------------


def _devices(service: dict[str, Any]) -> set[tuple[str, tuple[str, ...]]]:
    reserved = service.get('deploy', {}).get('resources', {}).get('reservations', {})
    return {(d['driver'], tuple(d['device_ids'])) for d in reserved.get('devices', [])}


def _grace(service: dict[str, Any]) -> float:
    text = service.get('stop_grace_period', '10s')
    return sum(
        int(n) * {'h': 3600, 'm': 60, 's': 1}[u] for n, u in re.findall(r'(\d+)([hms])', text)
    )


def _limit(svc: dict[str, Any]) -> int | None:
    value = svc.get('deploy', {}).get('resources', {}).get('limits', {}).get('memory')
    return None if value is None else int(value)


def _reservation(svc: dict[str, Any]) -> int | None:
    value = svc.get('deploy', {}).get('resources', {}).get('reservations', {}).get('memory')
    return None if value is None else int(value)


def test_the_combined_api_has_one_memory_limit_that_follows_the_footprint() -> None:
    assert _limit(_home('core')['api']) == 4352 * 1024**2
    env = {**_env('core'), 'OP_HOME_APP_MEM_LIMIT': '12g'}
    assert _limit(render(env, BASE, HOME, profiles=())['api']) == 12 * GIB


LIMITED = ('postgres', 'valkey', 'api', 'backup-worker', 'cropwright', 'phone-upload')


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_the_combined_container_and_the_data_stores_have_a_memory_limit(footprint: str) -> None:
    services = render(_env('core', footprint), BASE, HOME, profiles=('cropwright',))
    for name in LIMITED:
        assert _limit(services[name]), f'{name} has no memory limit under the {footprint} footprint'
    # The frame engine pins host memory unpredictably: a reservation, never a limit.
    assert _limit(services['frame-engine']) is None
    assert _reservation(services['frame-engine'])


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_the_home_reservations_are_smaller_than_the_scale_layouts(footprint: str) -> None:
    standard = render({}, BASE, profiles=())
    home = _home('core', footprint)
    smaller, larger = _reservation(home['frame-engine']), _reservation(standard['frame-engine'])
    assert smaller is not None
    assert larger is not None
    assert smaller < larger
    # The card reservation stays: the overlay only lowers the host-memory part.
    assert _devices(home['frame-engine']) == _devices(standard['frame-engine'])


def test_the_tiny_footprint_fits_a_host_of_eight_gib() -> None:
    """Limits of the capped containers plus the reservation of the engine, against the 8 GB of
    Docker memory the `tiny` footprint is for. A limit is the worst case: a backup can run while the
    app is busy, so the backup runner (its own container, decision D7) counts by its cap."""
    services = render(_env('core', 'tiny'), BASE, HOME, profiles=('cropwright',))
    capped = sum(_limit(services[n]) or 0 for n in LIMITED)
    reserved = _reservation(services['frame-engine']) or 0
    assert (capped + reserved) / GIB <= 7.5


def test_the_backup_runner_keeps_the_base_cap_unless_the_footprint_lowers_it() -> None:
    assert _limit(render({}, BASE, HOME, profiles=())['backup-worker']) == 2 * GIB
    tiny = render(_env('core', 'tiny'), BASE, HOME, profiles=())['backup-worker']
    assert _limit(tiny) == 768 * 1024**2


# --- the database connections -------------------------------------------------------------------

RESERVED_CONNECTIONS = 13  # maintenance (10) plus superuser_reserved_connections (3)
BEAT_CONNECTIONS = 2
MIGRATE_CONNECTIONS = 2
STREAM_WORKER_CONNECTIONS = 2
PLANNED_GPU_CHILDREN = (
    4  # the trainer image's worker starts from its ENTRYPOINT, not a compose command
)


def _members_children(footprint: str) -> int:
    """Pool children of the Celery members of `api`: their `--concurrency` comes from the footprint
    table (plan section 3.1; lane L1's run scripts read the same two keys)."""
    return int(fp.value(footprint, 'OP_HOME_BULK_CONCURRENCY')) + int(
        fp.value(footprint, 'OP_HOME_FAST_CONCURRENCY')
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
    children = _members_children(footprint)
    for service in services.values():
        command = ' '.join(str(c) for c in service.get('command') or [])
        if 'celery' in command and ' worker ' in f' {command} ':
            match = re.search(r'(?:--concurrency[= ]|-c )(\d+)', command)
            children += int(match.group(1)) if match else 0
    if {'training', 'evaluator'} & set(profiles):
        children += PLANNED_GPU_CHILDREN
    streams = STREAM_WORKER_CONNECTIONS * 2 if 'curation' in profiles else 0
    used = (
        total  # every API process's requests share the total
        + workers  # one poll connection each
        + children * (CHILD_POOL_SIZE + 2)
        + BEAT_CONNECTIONS
        + streams
        + MIGRATE_CONNECTIONS
    )
    limit = int(_footprint_env(footprint)['OP_PG_MAX_CONNECTIONS'])
    return used, limit - RESERVED_CONNECTIONS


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
def test_the_connection_total_stays_under_the_servers_limit(footprint: str, tier: str) -> None:
    services = _home(tier, footprint)
    used, allowed = _connections(footprint, services, TIERS[tier])
    assert used <= allowed, f'{footprint}/{tier}: {used} connections against {allowed}'


def test_a_footprint_whose_workers_outgrow_max_connections_is_caught() -> None:
    """The check fails when it should: the `tiny` stack against a small `max_connections`."""
    used, _ = _connections('tiny', _home('core'), ())
    assert used > 30 - RESERVED_CONNECTIONS


# --- the scale layout is unchanged --------------------------------------------------------------


def test_the_base_file_alone_is_still_one_container_per_queue() -> None:
    services = render({}, BASE, profiles=())
    assert 'worker' not in services
    assert 'worker-fast' not in services
    assert {'api-py', 'jobs-beat', 'jobs-worker', 'interactive-worker', 'backup-worker'} <= set(
        services
    )
    found = consumers(services)
    for queue in (
        TaskQueues.JOBS,
        TaskQueues.INTERACTIVE,
        TaskQueues.MEDIA_REMUX,
        TaskQueues.BACKUP,
    ):
        assert len(found[queue]) == 1
    assert _limit(services['api-py']) is None
    assert _reservation(services['frame-engine']) == 4 * GIB
    assert services['api-py'].get('entrypoint') is None
    assert services['api']['image'].split('/')[-1].startswith('openprocessor-server:')


def test_only_the_combined_container_itself_reaches_the_python_api_over_loopback() -> None:
    """``src/core/client_ip.py`` believes a forwarded address from loopback on this layout. A shared
    network namespace, or the port published on the host, would let someone else be that peer."""
    services = _all_home()
    assert {n: s['network_mode'] for n, s in services.items() if s.get('network_mode')} == {}
    assert [str(p['target']) for p in services['api']['ports']] == ['8000']


def test_the_home_layout_tells_cropwright_where_a_direct_upload_goes() -> None:
    """Its content security policy must name the bucket's address, so it reads the same settings."""
    wanted = {
        'OP_UPLOAD_DIRECT': 'true',
        'OP_STORAGE_URL': 's3://my-photos',
        'OP_STORAGE_S3_ENDPOINT': 'http://s3-local:9000',
        'OP_STORAGE_S3_PUBLIC_ENDPOINT': 'http://files.example.org:4614',
        'OP_STORAGE_S3_REGION': 'eu-west-2',
    }
    services = render({**_env('core'), **wanted}, BASE, HOME, profiles=('cropwright',))
    got = services['cropwright']['environment']
    assert {name: got.get(name) for name in wanted} == wanted
