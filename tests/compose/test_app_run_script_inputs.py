"""What the members' run scripts read and mount, against the rendered combined ``api`` service.

The run scripts (docker/app/s6-rc.d) take settings from the container's environment and expect the
mounts of the members they replace; the home overlay (deploy/compose/docker-compose.home.yml) has to carry both.
This renders ``docker compose config`` for the home layout and checks the container against the scripts,
so a script that reads a name nobody passes, or a mount the front needs and the overlay dropped, fails
here and not at the first start (plan 07 sections 3.1, 3.3 and 3.4).
Docs: https://docs.docker.com/reference/compose-file/services/ (``env_file``, ``volumes``, ``healthcheck``),
https://docs.docker.com/reference/compose-file/merge/ (a list merges by mount target).
"""

from __future__ import annotations

import re
import shutil
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, render
from compose._members import longruns, run_environment, run_text


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')

BASE = 'docker-compose.yml'
HOME = 'deploy/compose/docker-compose.home.yml'

# The sizing keys of the footprint table: the installer writes them to `.env`, which the service loads
# (env_file), so they reach the run scripts without an `environment:` entry. Each script has a default.
FROM_ENV_FILE = {
    'OP_HOME_BULK_CONCURRENCY',
    'OP_HOME_FAST_CONCURRENCY',
    'OP_HOME_MAX_MEMORY_PER_CHILD_KB',
}


@pytest.fixture(scope='module')
def api() -> dict[str, Any]:
    return render({}, BASE, HOME, profiles=())['api']


def _read_names(text: str) -> set[str]:
    """Variables a script reads with a default: ``${NAME:-default}``."""
    return set(re.findall(r'\$\{([A-Z][A-Z0-9_]*):-', text))


def test_every_name_a_run_script_reads_reaches_the_container(api: dict[str, Any]) -> None:
    # `docker compose config` leaves out an env_file that does not exist, so the overlay's own is read
    assert {f['path'] for f in _load_yaml(REPO_ROOT / HOME)['services']['api']['env_file']} == {
        './.install/managed.env',
        './.env',
    }
    for member in longruns():
        text = run_text(member)
        # a script may read its own name (`OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}`): that is a default
        # for something a person may set in `.env`, which the env_file carries
        reads = _read_names(text) - set(run_environment(member))
        unreached = reads - set(api['environment']) - FROM_ENV_FILE
        assert not unreached, (
            f'{member} reads {sorted(unreached)}, which the container does not carry'
        )


def test_the_sizing_keys_have_a_default_in_the_script_that_reads_them() -> None:
    for name in FROM_ENV_FILE:
        reads = [m for m in longruns() if name in _read_names(run_text(m))]
        assert len(reads) == 1, (name, reads)


def _mounts(api: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m['target']: m for m in api['volumes']}


def test_the_combined_container_carries_the_mounts_of_the_front(api: dict[str, Any]) -> None:
    mounts = _mounts(api)
    store = mounts['/data/store']
    assert not store.get('read_only')
    assert store['source'] == 'openprocessor-store'
    assert mounts['/data/store-cache']['source'] == 'openprocessor-store-cache'
    assert mounts['/data/keys/source_root']['read_only'] is True
    projects = mounts['/data/keys/project_state']
    assert projects['source'] == 'openprocessor-state'
    assert projects['volume']['subpath'] == 'projects'
    assert projects['read_only'] is True
    maintenance = mounts['/run/op-maintenance']
    assert maintenance['source'] == 'openprocessor-state'
    assert maintenance['volume']['subpath'] == 'maintenance'
    assert maintenance['read_only'] is True


def test_the_stream_workers_keys_are_where_their_run_scripts_look(api: dict[str, Any]) -> None:
    """Each key file is inside the one read-only folder mount of the keys (a folder, so a key written later by an
    atomic rename is seen: tests/compose/test_home_overlay.py)."""
    mounts = _mounts(api)
    for member in ('curation-detection', 'curation-vlm'):
        key_file = run_environment(member)['OP_SERVICE_KEY_FILE']
        folder, name = key_file.rsplit('/', 1)
        assert folder in mounts, member
        assert mounts[folder]['read_only'] is True
        assert mounts[folder]['source'].endswith('/secrets/service_keys'), member
        assert name in ('detection-worker', 'vlm-worker'), member


def test_the_container_check_is_the_one_the_plan_names(api: dict[str, Any]) -> None:
    assert api['healthcheck']['test'] == [
        'CMD',
        'python',
        '/app/scripts/healthcheck/app_healthcheck.py',
    ]


def test_the_run_folder_is_an_executable_tmpfs_the_members_write_under(api: dict[str, Any]) -> None:
    """Every member writes under /run (back-off record, metrics folders, the beat's schedule file), so
    none has a tmpfs of its own; s6 needs /run mounted `exec` and owned by the app user."""
    run = next(t for t in api['tmpfs'] if t.startswith('/run'))
    assert 'exec' in run.split(':', 1)[1].split(','), run
    assert 'uid=1000' in run
    assert not [t for t in api['tmpfs'] if t.startswith(('/run/op-', '/run/beat'))]
    assert api['environment']['S6_READ_ONLY_ROOT'] == '1'
