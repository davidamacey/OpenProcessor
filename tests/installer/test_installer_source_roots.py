"""OP_SOURCE_EXTRA_ROOTS: one list of extra source roots, mounted into every service that reads sources.

Before it, a second drive or share was hand-listed per service in docker-compose.local.yml, and one worker
(library-scan-worker) was missed: its metadata scan failed every run with "not under a configured photo
root". The overlay is generated (scripts/lib/source_roots.sh); the real-compose proof that no service that
mounts /data/source is left out is tests/compose/test_source_roots_overlay.py.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import env_file
from installer_harness import REPO_ROOT
from test_lifecycle import install


if TYPE_CHECKING:
    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib' / 'source_roots.sh'
TWO = 'archive=/srv/archive/photos,second=/srv/second'


def _bash(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            'bash',
            '-c',
            f'set -euo pipefail; source "{LIB.parent}/colors.sh"; source "{LIB}"; {script}',
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_the_list_is_read_as_alias_and_folder() -> None:
    done = _bash(f"source_roots_list ' {TWO} ,'")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['archive\t/srv/archive/photos', 'second\t/srv/second']


@pytest.mark.parametrize(
    ('value', 'why'),
    [
        ('archive', 'must be alias=/host/folder'),
        ('Archive=/srv/a', 'lowercase letters'),
        ('source=/srv/a', 'folder the services already use'),
        ('source_root=/srv/a', 'folder the services already use'),
        ('a=relative/path', 'absolute path'),
        ('a=/srv/a:b', 'absolute path'),
        ('a=/srv/$HOME', 'absolute path'),
        ('a=/srv/a,a=/srv/b', 'twice'),
    ],
)
def test_a_bad_list_is_refused_with_the_reason(value: str, why: str) -> None:
    done = _bash(f"source_roots_list '{value}'")
    assert done.returncode == 1
    assert why in done.stdout + done.stderr


def test_the_facts_name_every_service_that_mounts_a_source_root() -> None:
    json = (
        '{\n  "services": {\n'
        '    "alpha": {\n      "volumes": [\n        {\n          "target": "/data/source"\n        }\n      ]\n    },\n'
        '    "beta": {\n      "volumes": [\n        {\n          "target": "/data/keys/source_root"\n        }\n      ]\n    },\n'
        '    "gamma": {\n      "volumes": [\n        {\n          "target": "/data/store"\n        }\n      ]\n    }\n'
        '  }\n}\n'
    )
    done = _bash(f"source_roots_facts '{json}'")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['alpha\t1\t0', 'beta\t0\t1']


def test_the_overlay_gives_each_kind_of_service_its_own_target_and_variable() -> None:
    done = _bash(
        "source_roots_overlay $'archive\\t/srv/a\\nsecond\\t/srv/b' "
        "$'worker\\t1\\t0\\nfront\\t0\\t1\\nvideo-engine-0\\t1\\t0'"
    )
    assert done.returncode == 0, done.stderr
    services = {
        m.group(1): m.group(2)
        for m in re.finditer(r'^  ([\w-]+):\n((?:    .*\n)+)', done.stdout, re.M)
    }
    worker, front, engine = services['worker'], services['front'], services['video-engine-0']
    assert 'OP_SOURCE_PATH_ALIASES=archive=/data/archive,second=/data/second' in worker
    assert 'target: "/data/archive"' in worker
    assert 'target: "/data/second"' in worker
    assert 'OP_SOURCE_PATH_ALIASES' not in front
    assert 'target: "/data/keys/archive"' in front
    assert 'target: "/data/keys/second"' in front
    assert 'target: "/data/archive"' not in front
    assert (
        'VE_MEDIA_ROOTS=/data/store:/var/lib/openprocessor:/data/source:/data/archive:/data/second'
        in engine
    )
    assert 'OP_SOURCE_PATH_ALIASES' not in engine
    for block in (worker, front, engine):
        assert block.count('read_only: true') == block.count('type: bind')


def test_the_engine_base_roots_and_the_image_roots_are_the_same_list() -> None:
    dockerfile = (REPO_ROOT / 'docker' / 'video-engine' / 'Dockerfile').read_text()
    image_roots = re.search(r'VE_MEDIA_ROOTS=(\S+)', dockerfile)
    assert image_roots
    done = _bash('echo "${SOURCE_ROOTS_ENGINE_BASE[*]}"')
    assert set(done.stdout.split()) | {'/data/source'} == set(image_roots.group(1).split(':'))


def test_an_install_with_extra_roots_writes_the_list_and_the_overlay(shimmed: Shimmed) -> None:
    done = install(
        shimmed,
        '--skip-models',
        '--extra-source-root',
        'archive=/srv/archive/photos',
        '--extra-source-root',
        'second=/srv/second',
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert env_file(shimmed)['OP_SOURCE_EXTRA_ROOTS'] == TWO
    overlay = (shimmed.root / 'inst' / 'docker-compose.source-roots.yml').read_text()
    for service in ('library-worker', 'library-scan-worker', 'video-engine-0', 'api'):
        assert f'  {service}:\n' in overlay
    assert overlay.count('source: "/srv/archive/photos"') == 4
    again = install(shimmed, '--skip-models')
    assert again.returncode == 0, again.stderr[-2000:]
    assert env_file(shimmed)['OP_SOURCE_EXTRA_ROOTS'] == TWO


def test_an_install_without_extra_roots_writes_no_overlay(shimmed: Shimmed) -> None:
    done = install(shimmed, '--skip-models')
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'OP_SOURCE_EXTRA_ROOTS' not in env_file(shimmed)
    assert not (shimmed.root / 'inst' / 'docker-compose.source-roots.yml').exists()


def test_a_bad_extra_root_stops_the_install_before_anything_runs(shimmed: Shimmed) -> None:
    done = install(shimmed, '--skip-models', '--extra-source-root', 'Bad=/srv/x')
    assert done.returncode == 2
    assert 'lowercase letters' in done.stdout + done.stderr


def test_the_old_hand_written_aliases_and_the_new_list_do_not_mix(shimmed: Shimmed) -> None:
    assert install(shimmed, '--skip-models').returncode == 0
    with (shimmed.root / 'inst' / '.env').open('a') as fh:
        fh.write('OP_SOURCE_PATH_ALIASES=archive=/data/archive\n')
    done = install(shimmed, '--skip-models', '--extra-source-root', 'archive=/srv/archive/photos')
    assert done.returncode == 7
    assert 'both set' in done.stdout + done.stderr


def test_removing_the_list_removes_the_overlay_at_the_next_run(shimmed: Shimmed) -> None:
    assert install(shimmed, '--skip-models', '--extra-source-root', 'a=/srv/a').returncode == 0
    overlay = shimmed.root / 'inst' / 'docker-compose.source-roots.yml'
    assert overlay.exists()
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(
        '\n'.join(
            ln
            for ln in env_path.read_text().splitlines()
            if not ln.startswith('OP_SOURCE_EXTRA_ROOTS')
        )
        + '\n'
    )
    assert install(shimmed, '--skip-models').returncode == 0
    assert not overlay.exists()
