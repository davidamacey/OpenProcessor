"""The generated source-roots overlay against the real compose file and the real `compose config` output.

The guard against the miss that broke a library scan: for every profile of docker-compose.yml, every
service that mounts the photo source folder (/data/source, or /data/keys/source_root on the front and the
frame engine) must have every configured extra root too, and a new worker is covered with no edit here.
Docs: https://docs.docker.com/reference/cli/docker/compose/config/ (--format json, --profile '*' enables
every profile), https://docs.docker.com/reference/compose-file/merge/ (a mount of the same target replaces
the earlier one; `environment` merges by variable name, mapping and list forms alike).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from compose._helpers import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

ROOTS = {'archive': '/srv/archive/photos', 'second': '/srv/second'}
LIST = ','.join(f'{alias}={host}' for alias, host in ROOTS.items())
COMPOSE_ENV = {'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp'}
PY_TARGET = '/data/source'
KEYS_TARGET = '/data/keys/source_root'


def _install(tmp_path: Path, extra: str = LIST) -> Path:
    shutil.copy(REPO_ROOT / 'docker-compose.yml', tmp_path / 'docker-compose.yml')
    (tmp_path / '.env').write_text(
        f'OP_SOURCE_EXTRA_ROOTS={extra}\nOP_SOURCE_ROOT_HOST=/srv/photos\n'
    )
    return tmp_path


def _write_overlay(inst: Path) -> subprocess.CompletedProcess[str]:
    script = f"""set -euo pipefail
source "{REPO_ROOT}/scripts/lib/colors.sh"
source "{REPO_ROOT}/scripts/lib/compose_files.sh"
source "{REPO_ROOT}/scripts/lib/source_roots.sh"
dc() {{ (cd "{inst}" && docker compose -p op-roots-check --project-directory "{inst}" -f docker-compose.yml "$@"); }}
source_roots_write "{inst}"
"""
    return subprocess.run(
        ['bash', '-c', script],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
        env=COMPOSE_ENV,
    )


def _render(inst: Path, *files: str) -> dict:
    args = [arg for f in files for arg in ('-f', f)]
    done = subprocess.run(
        [
            'docker',
            'compose',
            '-p',
            'op-roots-check',
            *args,
            '--profile',
            '*',
            'config',
            '--format',
            'json',
        ],
        cwd=inst,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
        env=COMPOSE_ENV,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)['services']


@pytest.fixture(scope='module')
def rendered(tmp_path_factory: pytest.TempPathFactory) -> dict:
    inst = _install(tmp_path_factory.mktemp('roots'))
    done = _write_overlay(inst)
    assert done.returncode == 0, done.stdout + done.stderr
    return _render(inst, 'docker-compose.yml', 'docker-compose.source-roots.yml')


def _binds(service: dict) -> dict[str, str]:
    return {v['target']: v['source'] for v in service.get('volumes', []) if v['type'] == 'bind'}


def test_the_compose_file_has_services_of_both_kinds(rendered: dict) -> None:
    py = {n for n, s in rendered.items() if PY_TARGET in _binds(s)}
    keys = {n for n, s in rendered.items() if KEYS_TARGET in _binds(s)}
    # guards the guard: the services the miss was about, and the front and the frame engine
    assert {'library-worker', 'library-scan-worker', 'media-analyse-worker', 'video-engine-0'} <= py
    assert {'api', 'frame-engine'} <= keys


def test_every_service_that_mounts_the_source_folder_has_every_extra_root(rendered: dict) -> None:
    missing = []
    for name, service in rendered.items():
        binds = _binds(service)
        if PY_TARGET in binds:
            missing += [
                f'{name}: /data/{alias}'
                for alias, host in ROOTS.items()
                if binds.get(f'/data/{alias}') != host
            ]
        if KEYS_TARGET in binds:
            missing += [
                f'{name}: /data/keys/{alias}'
                for alias, host in ROOTS.items()
                if binds.get(f'/data/keys/{alias}') != host
            ]
    assert not missing, missing


def test_the_extra_roots_are_read_only_and_each_target_is_mounted_once(rendered: dict) -> None:
    for name, service in rendered.items():
        targets = [v['target'] for v in service.get('volumes', [])]
        assert len(targets) == len(set(targets)), name
        for mount in service.get('volumes', []):
            if mount['target'].startswith(
                ('/data/archive', '/data/second', '/data/keys/archive', '/data/keys/second')
            ):
                assert mount['read_only'] is True, (name, mount['target'])


def test_every_python_service_that_mounts_sources_names_the_aliases(rendered: dict) -> None:
    for name, service in rendered.items():
        if PY_TARGET in _binds(service) and not name.startswith('video-engine'):
            assert service['environment']['OP_SOURCE_PATH_ALIASES'] == (
                'archive=/data/archive,second=/data/second'
            ), name


def test_the_video_engines_read_every_root_the_workers_read(rendered: dict) -> None:
    for name in ('video-engine-0', 'video-engine-1'):
        roots = rendered[name]['environment']['VE_MEDIA_ROOTS'].split(':')
        assert roots == [
            '/data/store',
            '/var/lib/openprocessor',
            '/data/source',
            '/data/archive',
            '/data/second',
        ]
        # every root the engine may read is mounted in it
        assert set(roots) <= set(_binds(rendered[name])) | {'/data/store', '/var/lib/openprocessor'}


def test_without_extra_roots_there_is_no_overlay_and_the_base_file_is_unchanged(
    tmp_path: Path,
) -> None:
    inst = _install(tmp_path, extra='')
    assert _write_overlay(inst).returncode == 0
    assert not (inst / 'docker-compose.source-roots.yml').exists()
    engine = _render(inst, 'docker-compose.yml')['video-engine-0']
    assert 'VE_MEDIA_ROOTS' not in engine['environment']
