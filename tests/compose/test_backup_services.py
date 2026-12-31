"""The two services of the backup chapter and the folder the front reads (INTERFACE section 9).

``backup-worker`` is the one consumer of the ``backup`` queue and holds the owner and superuser passwords;
``backup-verify-db`` is the scratch PostgreSQL a verify restores into, built from the same image and command
as ``postgres``; the front reads the restore's maintenance folder from a read-only subpath of the state volume.
Docs: https://docs.docker.com/reference/compose-file/services/#volumes (long syntax, ``subpath``),
https://docs.docker.com/reference/compose-file/fragments/ (anchors),
https://docs.celeryq.dev/en/stable/reference/cli.html#celery-worker (``-Q``, ``--prefetch-multiplier``).
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml, _services, catalog_rows, overlay


WORKER = 'backup-worker'
VERIFY_DB = 'backup-verify-db'
SECRETS = '${OP_SECRETS_DIR:-./secrets}'
# A mode that only a set variable adds (`${VAR:+:ro}`) is no mode: these files render without it.
SHORT = re.compile(
    r'^(?P<source>.*):(?P<target>/[^:$]+)(?::(?P<mode>ro|rw)(?:,\w+)*|\$\{\w+:\+:ro\})?$'
)

# target -> (source, read_only): every mount of the worker, written from INTERFACE section 9
WORKER_MOUNTS: dict[str, tuple[str, bool]] = {
    '/run/secrets/op_pg/app_password': (f'{SECRETS}/postgres/app_password', True),
    '/run/secrets/op_pg/owner_password': (f'{SECRETS}/postgres/owner_password', True),
    '/run/secrets/op_pg/super_password': (f'{SECRETS}/postgres/super_password', True),
    '/run/secrets/op_pg/vector_password': (f'{SECRETS}/postgres/vector_password', True),
    '/run/secrets/op_valkey/password': (f'{SECRETS}/valkey/password', True),
    '/run/secrets/op_s3': (f'{SECRETS}/storage_s3', True),
    '/run/secrets/op_backup': (f'{SECRETS}/backup', True),
    '/backup/local': ('${OP_BACKUP_DIR:-./library-backup}', False),
    '/data/store': ('openprocessor-store', False),
    '/var/lib/openprocessor': ('openprocessor-state', False),
    '/models': ('./models', False),
    '/pgdata': ('openprocessor-pg', True),
    '/data/source': ('${OP_SOURCE_ROOT_HOST:-./data/source}', True),
    '/install/.env': ('./.env', True),
    '/install/managed.env': ('./.install/managed.env', True),
    '/install/docker-compose.yml': ('./docker-compose.yml', True),
}


def _mounts(service: dict[str, Any]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for entry in service.get('volumes') or []:
        if isinstance(entry, dict):
            found[entry['target']] = {
                'source': entry['source'],
                'read_only': bool(entry.get('read_only')),
                'subpath': (entry.get('volume') or {}).get('subpath'),
            }
            continue
        match = SHORT.match(entry)
        assert match, entry
        found[match['target']] = {
            'source': match['source'],
            'read_only': match['mode'] == 'ro',
            'subpath': None,
        }
    return found


@pytest.fixture(scope='module')
def services() -> dict[str, dict[str, Any]]:
    return _services()


def _command(service: dict[str, Any]) -> str:
    command = service['command']
    return command if isinstance(command, str) else ' '.join(command)


def test_the_worker_is_the_one_consumer_of_the_backup_queue_one_job_at_a_time(services) -> None:
    command = _command(services[WORKER])
    assert re.search(r'celery -A src\.tasks\.app worker -Q backup(?: |$)', command)
    assert re.search(r'(?:-c|--concurrency)[= ]1(?: |$)', command)
    assert '--prefetch-multiplier=1' in command
    assert '--max-tasks-per-child=1' in command
    consumers = [
        name
        for name, service in services.items()
        if re.search(r'-Q [\w,]*\bbackup\b', _command(service) if 'command' in service else '')
    ]
    assert consumers == [WORKER]


def test_the_worker_is_hardened_and_published_nowhere(services) -> None:
    worker = services[WORKER]
    assert worker['init'] is True
    assert 'no-new-privileges:true' in worker['security_opt']
    assert worker['cap_drop'] == ['ALL']
    assert 'cap_add' not in worker
    assert 'ports' not in worker
    assert 'profiles' not in worker, 'a backup is part of the default stack'
    assert 'volumes-init' in worker['depends_on']
    assert worker['depends_on']['db-migrate']['condition'] == 'service_completed_successfully'
    assert 'backup' in ' '.join(worker['healthcheck']['test'])


def test_the_worker_mounts_exactly_what_the_interface_lists_with_these_modes(services) -> None:
    mounts = _mounts(services[WORKER])
    own = {t: (m['source'], m['read_only']) for t, m in mounts.items() if t not in ('/pgdata',)}
    expected = {t: v for t, v in WORKER_MOUNTS.items() if t != '/pgdata'}
    assert own == expected
    assert mounts['/pgdata']['source'] == 'openprocessor-pg'
    assert mounts['/pgdata']['read_only'] is True
    assert mounts['/pgdata']['subpath'], 'only a folder of the cluster, never the whole volume'


def test_the_worker_dumps_as_the_owner_and_restores_as_the_superuser_straight_to_postgres(
    services,
) -> None:
    env = '\n'.join(services[WORKER]['environment'])
    assert 'OP_DB_OWNER_PASSWORD_FILE=/run/secrets/op_pg/owner_password' in env
    assert 'OP_DB_SUPER_PASSWORD_FILE=/run/secrets/op_pg/super_password' in env
    assert 'OP_DB_DIRECT_HOST=${OP_DB_DIRECT_HOST:-postgres}' in env
    assert 'OP_STORAGE_SCRATCH_ROOT=/var/lib/openprocessor/scratch' in env


def test_only_the_worker_reads_the_backup_secrets(services) -> None:
    holders = [
        name for name, service in services.items() if '/run/secrets/op_backup' in _mounts(service)
    ]
    assert holders == [WORKER]


def test_the_verify_database_is_the_postgres_image_and_command_through_the_anchors() -> None:
    text = (REPO_ROOT / 'docker-compose.yml').read_text()
    assert re.search(r'^    image: &postgres_image ', text, re.M)
    assert re.search(r'^    command: &postgres_command$', text, re.M)
    assert re.search(
        r'^  backup-verify-db:\n(?:    .*\n|\n)*?    image: \*postgres_image$', text, re.M
    )
    assert re.search(r'^    command: \*postgres_command$', text, re.M)


def test_the_verify_database_has_the_same_image_and_command_after_parsing(services) -> None:
    verify, live = services[VERIFY_DB], services['postgres']
    assert verify['image'] == live['image']
    assert verify['command'] == live['command']
    assert any('shared_preload_libraries=' in part for part in verify['command'])


def test_the_verify_database_is_private_has_its_own_data_and_names_a_missing_password(
    services,
) -> None:
    verify = services[VERIFY_DB]
    assert 'ports' not in verify
    assert 'profiles' not in verify
    mounts = _mounts(verify)
    assert mounts['/var/lib/postgresql'] == {
        'source': 'openprocessor-backup-scratch',
        'read_only': False,
        'subpath': None,
    }
    assert mounts['/run/secrets/verify_db_password'] == {
        'source': f'{SECRETS}/backup/verify_db_password',
        'read_only': True,
        'subpath': None,
    }
    assert 'POSTGRES_PASSWORD_FILE=/run/secrets/verify_db_password' in verify['environment']
    script = ' '.join(verify['entrypoint'])
    assert 'secrets/backup/verify_db_password' in script, 'the message names the file'
    assert 'exit 1' in script
    assert verify['restart'] == 'on-failure:3', 'a missing password is not a restart loop'
    assert 'openprocessor-backup-scratch' in _load_yaml(REPO_ROOT / 'docker-compose.yml')['volumes']


def test_the_front_reads_the_maintenance_folder_from_a_read_only_subpath(services) -> None:
    mounts = _mounts(services['api'])
    assert mounts['/run/op-maintenance'] == {
        'source': 'openprocessor-state',
        'read_only': True,
        'subpath': 'maintenance',
    }
    assert mounts['/data/keys/project_state']['subpath'] == 'projects', (
        'the other mount is unchanged'
    )


def test_the_init_service_makes_the_maintenance_folder_before_anything_mounts_it(services) -> None:
    script = ' '.join(services['volumes-init']['command'])
    assert '/var/lib/openprocessor/maintenance' in script
    assert 'volumes-init' in services['api']['depends_on']


def test_the_dev_overlay_builds_the_worker_like_every_python_worker() -> None:
    dev = _load_yaml(overlay('dev'))['services']
    assert dev[WORKER]['build'] == dev['periodic-worker']['build']
    assert dev[WORKER]['volumes'] == dev['periodic-worker']['volumes']


def test_the_catalog_names_the_backup_folder() -> None:
    assert catalog_rows()['OP_BACKUP_DIR']['default'] == './library-backup'


HARNESS = REPO_ROOT / 'docker' / 'test' / 'compose.yml'


def _harness() -> dict[str, dict[str, Any]]:
    return _load_yaml(HARNESS)['services']


def test_the_harness_has_the_backup_worker_twin_and_only_it_consumes_the_queue() -> None:
    harness = _harness()
    command = _command(harness[WORKER])
    assert re.search(r'celery -A src\.tasks\.app worker -Q backup(?: |$)', command)
    assert '--prefetch-multiplier=1' in command
    assert '--max-tasks-per-child=1' in command
    consumers = [
        name
        for name, service in harness.items()
        if re.search(r'-Q [\w,]*\bbackup\b', _command(service) if 'command' in service else '')
    ]
    assert consumers == [WORKER]


def test_the_harness_backup_worker_holds_what_the_deploy_one_holds() -> None:
    harness, deploy = _harness(), _services()
    mounts = _mounts(harness[WORKER])
    for target in (
        '/run/secrets/op_pg/app_password',
        '/run/secrets/op_pg/owner_password',
        '/run/secrets/op_pg/super_password',
        '/run/secrets/op_pg/vector_password',
        '/run/secrets/op_valkey/password',
        '/run/secrets/op_backup',
        '/backup/local',
    ):
        assert target in mounts, target
        assert mounts[target]['read_only'] == WORKER_MOUNTS[target][1], target
    env = harness[WORKER]['environment']
    env_keys = set(env) if isinstance(env, dict) else {e.split('=', 1)[0] for e in env}
    deploy_keys = {e.split('=', 1)[0] for e in deploy[WORKER]['environment']}
    for key in (
        'OP_DB_OWNER_PASSWORD_FILE',
        'OP_DB_SUPER_PASSWORD_FILE',
        'OP_DB_VECTOR_PASSWORD_FILE',
        'OP_DB_DIRECT_HOST',
    ):
        assert key in env_keys
        assert key in deploy_keys
    assert 'backup' in ' '.join(harness[WORKER]['healthcheck']['test'])


def test_the_harness_has_the_verify_database_the_worker_restores_into() -> None:
    harness = _harness()
    verify = harness[VERIFY_DB]
    assert verify['image'] == harness['postgres']['image']
    assert verify['command'] == harness['postgres']['command']
    assert 'ports' not in verify
    assert '/run/secrets/verify_db_password' in _mounts(verify)
    assert 'verify_db_password' in ' '.join(harness['verify-data-init']['entrypoint'])


@pytest.mark.parametrize('overlay', ['compose.built.yml', 'compose.store-s3.yml'])
def test_every_harness_overlay_that_lists_the_workers_lists_the_backup_worker(overlay) -> None:
    services = _load_yaml(REPO_ROOT / 'docker' / 'test' / overlay)['services']
    assert WORKER in services
    assert 'periodic-worker' in services


# --- a crash in the swap resumes with no hand on the database (C11-9) ---------------------------------------
# The start gate of the swap's processes and db-migrate read the swap journal (src/db/schema_check.py
# swap_journal_open); db-migrate skips while it is open, so no start waits on a database the swap holds.


@pytest.mark.parametrize('name', ['db-migrate', 'jobs-beat'])
def test_the_swap_journal_readers_without_the_state_volume_read_the_maintenance_folder(
    services, name: str
) -> None:
    mounts = _mounts(services[name])
    assert mounts['/var/lib/openprocessor/maintenance'] == {
        'source': 'openprocessor-state',
        'read_only': True,
        'subpath': 'maintenance',
    }
    assert services[name]['depends_on']['volumes-init']['condition'] == (
        'service_completed_successfully'
    ), 'volumes-init makes the folder a subpath mount needs'


@pytest.mark.parametrize('name', [WORKER, 'periodic-worker'])
def test_the_executor_and_the_stall_tick_read_the_journal_from_the_state_volume(
    services, name: str
) -> None:
    assert _mounts(services[name])['/var/lib/openprocessor']['source'] == 'openprocessor-state'


def test_the_harness_db_migrate_reads_the_journal_where_the_workers_write_it() -> None:
    harness = _harness()
    migrate = harness['db-migrate']
    env = migrate['environment']
    env = dict(e.split('=', 1) for e in env) if isinstance(env, list) else env
    state = env['OP_STATE_DIR']
    assert state == harness['backup-worker']['environment']['OP_STATE_DIR']
    assert _mounts(migrate)[f'{state}/maintenance']['read_only']
    assert f'{state}/maintenance' in ' '.join(harness['verify-data-init']['entrypoint'])


def test_the_harness_backup_worker_starts_without_the_api_like_the_deploy_one() -> None:
    """``compose start backup-worker`` after a crash must not wait on the API, whose own gate needs the live
    database the swap holds closed."""
    depends = _harness()[WORKER]['depends_on']
    assert 'api' not in depends
    assert depends['db-migrate']['condition'] == 'service_completed_successfully'
    assert depends['postgres']['condition'] == 'service_healthy'


def test_the_live_harness_makes_the_backup_secrets_an_install_makes() -> None:
    """``backup init`` refuses a place with no password file, so a harness without the files of
    ``ensure_backup_secrets`` can make no backup place and no restore point (``tests/live/test_live_restore.py``)."""
    library = (REPO_ROOT / 'scripts' / 'lib' / 'secrets_control_plane.sh').read_text(
        encoding='utf-8'
    )
    body = library[library.index('ensure_backup_secrets() {') :]
    made = re.findall(r'_cp_ensure_base64_file "\$sdir/([\w/]+)"', body[: body.index('\n}\n')])
    assert made == ['local/repository_password', 'verify_db_password']
    harness = _load_yaml(REPO_ROOT / 'docker' / 'test' / 'compose.yml')['services']
    script = ' '.join(harness['verify-data-init']['entrypoint'])
    for name in made:
        assert f'> /verify-data/secrets/backup/{name}\n' in script, name
    assert _mounts(harness[WORKER])['/run/secrets/op_backup']['read_only']
