"""The installer's computed values live in ``.install/managed.env``; ``.env`` keeps the starter names and what a person
sets (plan 25 card E4a, section 4.3).

A key goes to ``.env`` when the starter template (class A) names it, to ``.install/managed.env`` otherwise; a value a
person puts in ``.env`` wins over the computed one (compose reads managed.env first and .env second), and the
installer never overwrites it. Every reader of ``.env`` that needs a computed value reads both files.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

from _setup_dry_run_helpers import configure, env_only
from compose._helpers import catalog_rows
from installer_harness import REPO_ROOT, install
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib'
_ASSIGNED = re.compile(r'^([A-Z_][A-Z0-9_]*)=(.*)$', re.MULTILINE)


def _assigned(path: Path) -> dict[str, str]:
    return dict(_ASSIGNED.findall(path.read_text()))


def _starter_names() -> set[str]:
    return {name for name, row in catalog_rows().items() if row['class'] == 'A'}


def _inst(shimmed: Shimmed) -> Path:
    return shimmed.root / 'inst'


def _managed(shimmed: Shimmed) -> dict[str, str]:
    return _assigned(_inst(shimmed) / '.install' / 'managed.env')


def test_a_fresh_install_writes_only_the_starter_names_to_env(shimmed: Shimmed) -> None:
    done = install(shimmed, '--skip-models')
    assert done.returncode == 0, done.stderr[-2000:]
    in_env = set(_assigned(_inst(shimmed) / '.env'))
    assert in_env <= _starter_names(), sorted(in_env - _starter_names())
    managed = _managed(shimmed)
    assert {'GPU_PROFILE', 'API_WORKERS', 'OP_API_IMAGE'} <= set(managed)
    assert not set(managed) & (in_env - set(managed)), (
        'a name sits in both files with different roles'
    )


def test_a_computed_value_is_only_in_managed_env_and_a_starter_value_only_in_env(
    shimmed: Shimmed,
) -> None:
    assert install(shimmed, '--skip-models').returncode == 0
    env = env_only(shimmed)
    managed = _managed(shimmed)
    assert 'GPU_PROFILE' in managed
    assert 'GPU_PROFILE' not in env
    assert env['OP_TIERS']
    assert not set(managed) & _starter_names(), 'a starter name is in managed.env'


def test_a_person_value_in_env_survives_a_rerun_and_is_not_copied_to_managed_env(
    shimmed: Shimmed,
) -> None:
    assert install(shimmed, '--skip-models').returncode == 0
    inst = _inst(shimmed)
    computed = _managed(shimmed)['OP_PG_SHARED_BUFFERS']
    (inst / '.env').write_text((inst / '.env').read_text() + 'OP_PG_SHARED_BUFFERS=7GB\n')
    again = install(shimmed, '--skip-models')
    assert again.returncode == 0, again.stderr[-2000:]
    assert env_only(shimmed)['OP_PG_SHARED_BUFFERS'] == '7GB'
    assert _managed(shimmed)['OP_PG_SHARED_BUFFERS'] == computed
    assert 'keeping your OP_PG_SHARED_BUFFERS=7GB' in again.stdout + again.stderr


def test_an_explicit_option_replaces_a_person_value_of_a_computed_key(shimmed: Shimmed) -> None:
    """`env_set` is the installer owning the value (a flag): it writes managed.env and drops the .env line, or the
    older .env value would still win in compose."""
    assert install(shimmed, '--skip-models').returncode == 0
    inst = _inst(shimmed)
    (inst / '.env').write_text((inst / '.env').read_text() + 'HF_HUB_OFFLINE=0\n')
    again = install(shimmed, '--skip-models', '--offline-models')
    assert again.returncode == 0, again.stderr[-2000:]
    assert 'HF_HUB_OFFLINE' not in env_only(shimmed)
    assert _managed(shimmed)['HF_HUB_OFFLINE'] == '1'


def test_the_cli_passes_both_files_to_compose_in_order(shimmed: Shimmed) -> None:
    assert install(shimmed, '--skip-models').returncode == 0
    inst = _inst(shimmed)
    shimmed.log.write_text('')
    assert cli(shimmed, inst, 'status').returncode in (0, 1)
    compose_calls = [ln for ln in shimmed.log.read_text().splitlines() if ' compose ' in f' {ln} ']
    assert compose_calls
    for call in compose_calls:
        if '--env-file' not in call:
            continue
        assert f'--env-file {inst}/.install/managed.env --env-file {inst}/.env' in call, call


def test_the_installer_passes_both_files_to_compose_in_order(shimmed: Shimmed) -> None:
    done = configure(shimmed)
    assert done.returncode == 0, done.stderr[-2000:]
    inst = _inst(shimmed)
    calls = [ln for ln in shimmed.log.read_text().splitlines() if '--env-file' in ln]
    assert calls
    assert any(
        f'--env-file {inst}/.install/managed.env --env-file {inst}/.env' in ln for ln in calls
    )


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin'},
    )


def test_the_readers_see_the_computed_value_and_a_person_value_wins(tmp_path: Path) -> None:
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'managed.env').write_text('OP_MODEL_PRELOAD=a,b\nGPU_PROFILE=small\n')
    (tmp_path / '.env').write_text('GPU_PROFILE=full\nAPI_PORT=4603\n')
    done = _bash(
        f'source "{LIB}/compose_files.sh"; '
        f'compose_setting "{tmp_path}" OP_MODEL_PRELOAD; compose_setting "{tmp_path}" GPU_PROFILE; '
        f'compose_setting "{tmp_path}" API_PORT'
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ['a,b', 'full', '4603']
