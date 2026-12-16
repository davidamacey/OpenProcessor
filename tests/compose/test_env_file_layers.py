"""Every service reads the installer's computed values first and the person's ``.env`` second (plan 25 card E4a,
section 4.3), and the settings import of an upgrade can read the files the 0.7.0 API mounted.

Compose docs: ``env_file`` is a list read in order, a later file wins, and ``required: false`` skips a missing file
(https://docs.docker.com/reference/compose-file/services/#env_file); the ``--env-file`` option may repeat, the later
file wins (https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/#substitute-with---env-file).
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services, compose_files, render


if TYPE_CHECKING:
    from pathlib import Path

LAYERS = [
    {'path': './.install/managed.env', 'required': False},
    {'path': './.env', 'required': False},
]


def _env_file_services() -> list[tuple[str, str, object]]:
    found = []
    for path in compose_files():
        for name, service in (_load_yaml(path).get('services') or {}).items():
            if 'env_file' in service:
                found.append((path.name, name, service['env_file']))
    return found


def test_there_are_services_that_read_the_env_files() -> None:
    assert len(_env_file_services()) >= 28


@pytest.mark.parametrize(('file', 'name', 'env_file'), _env_file_services())
def test_a_service_reads_the_managed_file_then_the_env_file(
    file: str, name: str, env_file: object
) -> None:
    assert env_file == LAYERS, f'{file}: {name}'


def test_a_person_value_in_env_beats_the_installer_value_in_the_interpolation(
    tmp_path: Path,
) -> None:
    """`docker compose --env-file managed --env-file .env config`: the later file wins; a key only the managed
    file has is used."""
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'managed.env').write_text('API_PORT=4701\nOP_PG_MAX_CONNECTIONS=111\n')
    (tmp_path / '.env').write_text('API_PORT=4702\n')
    done = subprocess.run(
        [
            'docker', 'compose', '-p', 'op-e4a-check',
            '--env-file', str(tmp_path / '.install' / 'managed.env'),
            '--env-file', str(tmp_path / '.env'),
            '-f', str(REPO_ROOT / 'docker-compose.yml'),
            'config', '--format', 'json',
        ],
        check=True, capture_output=True, text=True, timeout=60,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp'},
        cwd=REPO_ROOT,
    )  # fmt: skip
    text = done.stdout
    assert '"4702"' in text
    assert '"4701"' not in text


def test_db_migrate_reads_the_paths_the_070_api_mounted_read_only() -> None:
    """The settings import runs in `db-migrate` and reads the region-profile and prompt-pack files the old `.env`
    named (OP_REGION_PROFILE_PATH, OP_PROMPT_PACK_PATH and OP_PROMPT_PACK_PATHS, the item-text profile paths): the
    source folder, the store and the model cache, besides ./data and the baked /app/examples."""
    # `${VAR:-default}:/target:ro` holds colons of its own: split from the right.
    mounts = {
        entry.rsplit(':', 2)[1]: entry.rsplit(':', 2)[2]
        for entry in _services()['db-migrate']['volumes']
        if isinstance(entry, str) and entry.count(':') >= 2
    }
    for target in ('/data/source', '/data/store', '/app/pytorch_models'):
        assert mounts.get(target) == 'ro', f'{target} is not mounted read-only: {mounts}'


def test_every_extra_source_root_reaches_db_migrate_through_its_source_mount() -> None:
    """docker-compose.source-roots.yml is generated for each service that mounts /data/source, so mounting it on
    db-migrate is what puts an extra root (a second drive) there too (scripts/lib/source_roots.sh)."""
    services = render({'OP_SOURCE_ROOT_HOST': '/srv/photos'}, profiles=())
    targets = {v['target']: v for v in services['db-migrate']['volumes']}
    assert targets['/data/source']['source'] == '/srv/photos'
    assert targets['/data/source']['read_only'] is True
