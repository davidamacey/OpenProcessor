"""An upgrade rewrites a 0.7.0 ``.env`` once into the short starter file (plan 25 card E4a, section 4.4 step 4).

The new ``.env`` is the starter template with the old file's starter values filled in, then one block "Your settings
kept from 0.7.0" with every other uncommented line of the old file that a person set: a name whose value equals what
the installer computed (``.install/managed.env``) or the 0.7.0 template default is dropped. The old file stays as
``.env.pre-0.8.0`` (mode 600). Nothing a person set is lost, and a second run changes nothing.
"""

from __future__ import annotations

import re
import shutil
import stat
import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT, install
from test_ownership_and_rerun import env_value
from test_settings_import_run import _v070_install


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib'
HEADER = (REPO_ROOT / 'env.template').read_text().splitlines()[0]
_ASSIGNED = re.compile(r'^([A-Z_][A-Z0-9_]*)=(.*)$', re.MULTILINE)

OLD_ENV = """\
# my notes about this install
COMPOSE_PROJECT_NAME=photos
API_PORT=4650
PHONE_UPLOAD_PORT=4617
OP_FACES_ENABLED=false
GPU_PROFILE=small
API_WORKERS=8
GRAFANA_PORT=4605
OP_PG_SHARED_BUFFERS=9GB
OP_PG_WORK_MEM=64MB
MY_OWN_SETTING=hello world
#OP_PUBLIC_URL=https://commented.example
"""
OLD_MANAGED = 'GPU_PROFILE=small\nAPI_WORKERS=8\nOP_PG_SHARED_BUFFERS=4GB\nOP_PG_WORK_MEM=64MB\n'


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin'},
    )


def _project(tmp_path: Path) -> Path:
    proj = tmp_path / 'proj'
    (proj / '.install').mkdir(parents=True)
    shutil.copy(REPO_ROOT / 'env.template', proj / 'env.template')
    (proj / '.env').write_text(OLD_ENV)
    (proj / '.env').chmod(0o644)
    (proj / '.install' / 'managed.env').write_text(OLD_MANAGED)
    return proj


def _generate(proj: Path) -> subprocess.CompletedProcess:
    return _bash(
        f'source "{LIB}/env_generator.sh"; env_generate "{proj}/env.template" "{proj}/.env"'
    )


def test_the_old_file_becomes_the_starter_with_its_starter_values_filled_in(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    done = _generate(proj)
    assert done.returncode == 0, done.stderr
    text = (proj / '.env').read_text()
    assert text.splitlines()[0] == HEADER
    values = dict(_ASSIGNED.findall(text))
    assert values['COMPOSE_PROJECT_NAME'] == 'photos'
    assert values['API_PORT'] == '4650'
    assert values['OP_FACES_ENABLED'] == 'false'
    assert stat.S_IMODE((proj / '.env').stat().st_mode) == 0o600


def test_only_what_a_person_set_is_kept_after_the_starter_values(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    done = _generate(proj)
    assert done.returncode == 0
    assert 'your own value of OP_PG_SHARED_BUFFERS stays and wins' in done.stdout
    text = (proj / '.env').read_text()
    block = text.split('Your settings kept from 0.7.0', 1)[1]
    kept = dict(_ASSIGNED.findall(block))
    assert kept == {'OP_PG_SHARED_BUFFERS': '9GB', 'MY_OWN_SETTING': 'hello world'}
    # computed values equal to managed.env, 0.7.0 template defaults and starter names are not repeated there
    for dropped in ('GPU_PROFILE', 'API_WORKERS', 'OP_PG_WORK_MEM', 'GRAFANA_PORT', 'API_PORT'):
        assert dropped not in kept


def test_the_old_file_is_kept_whole_as_pre_080_in_mode_600(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    assert _generate(proj).returncode == 0
    old = proj / '.env.pre-0.8.0'
    assert old.read_text() == OLD_ENV
    assert stat.S_IMODE(old.stat().st_mode) == 0o600


def test_a_second_run_changes_nothing_and_keeps_the_first_backup(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    assert _generate(proj).returncode == 0
    first = (proj / '.env').read_text()
    assert _generate(proj).returncode == 0
    assert (proj / '.env').read_text() == first
    assert (proj / '.env.pre-0.8.0').read_text() == OLD_ENV


def test_no_value_reaches_an_argument(tmp_path: Path) -> None:
    """awk is the only program that sees the values; a wrapper in front of it records every argument it gets."""
    proj = _project(tmp_path)
    (proj / '.env').write_text(OLD_ENV + 'OP_SECRET_LOOKING_THING=hunter2-value\n')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    wrapper = bin_dir / 'awk'
    wrapper.write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$@" >> "{tmp_path}/argv"\nexec /usr/bin/awk "$@"\n'
    )
    wrapper.chmod(0o755)
    done = subprocess.run(
        [
            'bash',
            '-c',
            f'source "{LIB}/env_generator.sh"; env_generate "{proj}/env.template" "{proj}/.env"',
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': f'{bin_dir}:/usr/bin:/bin'},
    )
    assert done.returncode == 0, done.stderr
    assert 'hunter2-value' in (proj / '.env').read_text()
    argv = (tmp_path / 'argv').read_text()
    assert 'GRAFANA_PORT=4605' in argv  # the wrapper ran: awk got the defaults, which are no secret
    assert 'hunter2-value' not in argv
    assert 'hello world' not in argv


def test_an_upgrade_of_an_installed_070_env_keeps_every_value_a_person_set(
    shimmed: Shimmed,
) -> None:
    inst = _v070_install(shimmed)
    (inst / '.install' / 'env-rewritten-0.8.0').unlink()  # a 0.7.0 install has no marker
    old = (
        (inst / '.env').read_text().split('\n', 1)[1]
    )  # without the starter file's header: the shape of 0.7.0
    (inst / '.env').write_text(
        '# =====\n# OpenProcessor Configuration Template\n'
        + old
        + 'OP_PG_SHARED_BUFFERS=9GB\nMY_OWN_SETTING=hello world\n'
    )
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    text = (inst / '.env').read_text()
    assert text.splitlines()[0] == HEADER
    values = dict(_ASSIGNED.findall(text))
    assert values['OP_PG_SHARED_BUFFERS'] == '9GB'
    assert values['MY_OWN_SETTING'] == 'hello world'
    assert 'Your settings kept from 0.7.0' in text
    assert (inst / '.env.pre-0.8.0').is_file()
    assert 'MY_OWN_SETTING=hello world' in (inst / '.env.pre-0.8.0').read_text()


DETECTOR_KEY = 'OP_INGEST_PRIMARY_DETECTOR_MODEL'


def _v070_with_detector(shimmed: Shimmed, model: str) -> Path:
    """A 0.7.0 install: the primary detector is in ``.env`` (0.7.0 wrote it there) and there is no marker."""
    inst = _v070_install(shimmed)
    (inst / '.install' / 'env-rewritten-0.8.0').unlink()
    managed = inst / '.install' / 'managed.env'
    managed.write_text(
        ''.join(
            line
            for line in managed.read_text().splitlines(keepends=True)
            if not line.startswith(f'{DETECTOR_KEY}=')
        )
    )
    env = inst / '.env'
    env.write_text(env.read_text() + f'{DETECTOR_KEY}={model}\n')
    return inst


def test_an_upgrade_from_070_follows_the_new_default_detector_and_says_so(shimmed: Shimmed) -> None:
    inst = _v070_with_detector(shimmed, 'yolov11_small_trt_end2end')
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    assert env_value(inst / '.env', DETECTOR_KEY) == 'yolo26_small_trt'
    assert 'detector    : yolo26_small_trt, the new default' in done.stdout


def test_an_upgrade_from_070_keeps_a_detector_a_person_chose(shimmed: Shimmed) -> None:
    inst = _v070_with_detector(shimmed, 'my_parts_detector')
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    assert env_value(inst / '.env', DETECTOR_KEY) == 'my_parts_detector'
    assert 'the new default' not in done.stdout


def test_a_rerun_keeps_the_old_default_detector_a_person_set_again(shimmed: Shimmed) -> None:
    assert install(shimmed, '--skip-models').returncode == 0
    inst = shimmed.root / 'inst'
    env = inst / '.env'
    env.write_text(env.read_text() + f'{DETECTOR_KEY}=yolov11_small_trt_end2end\n')
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    assert env_value(env, DETECTOR_KEY) == 'yolov11_small_trt_end2end'


# --- the 0.7.0 managed.env: its retired names, renamed computed values, and the one-time marker -------------------

RETIRED = LIB / 'retired_env.sh'
OLD_MANAGED_070 = (
    'TRITON_GPU_ID=2\n'
    'OP_TRITON_IMAGE=\n'
    'SEGMENTER_INSTANCES=1\n'
    'OP_TRITON_PRELOAD=yolo_a,yolo_b\n'
    'OP_HOME_TRITON_MEM_RESERVATION=6g\n'
    'OP_PG_SHARED_BUFFERS=4GB\n'
)


def _upgrade(proj: Path, *, refuse: bool = False) -> subprocess.CompletedProcess:
    """The installer's order: migrate the retired names, refuse what is left, then env_generate."""
    return _bash(
        f'source "{LIB}/retired_env.sh"; source "{LIB}/env_generator.sh"\n'
        f'migrate_retired_env "{proj}/.env" || exit 1\n'
        + (f'(refuse_retired_env "{proj}/.env") || exit 2\n' if refuse else '')
        + f'env_generate "{proj}/env.template" "{proj}/.env"'
    )


def _names(path: Path) -> dict[str, str]:
    return dict(_ASSIGNED.findall(path.read_text()))


def test_a_070_managed_env_loses_its_retired_names_and_the_installer_would_start(
    tmp_path: Path,
) -> None:
    proj = _project(tmp_path)
    (proj / '.env').write_text(OLD_ENV + 'TRITON_GPU_ID=2\nOP_TRITON_PRELOAD=yolo_a,yolo_b\n')
    (proj / '.install' / 'managed.env').write_text(OLD_MANAGED_070)
    done = _upgrade(proj, refuse=True)
    assert done.returncode == 0, done.stdout + done.stderr
    managed = _names(proj / '.install' / 'managed.env')
    for gone in (
        'TRITON_GPU_ID',
        'OP_TRITON_IMAGE',
        'SEGMENTER_INSTANCES',
        'OP_TRITON_PRELOAD',
        'OP_HOME_TRITON_MEM_RESERVATION',
    ):
        assert gone not in managed
    assert managed['OP_MODEL_PRELOAD'] == 'yolo_a,yolo_b'
    assert managed['OP_HOME_ENGINE_MEM_RESERVATION'] == '6g'
    assert managed['OP_PG_SHARED_BUFFERS'] == '4GB'
    backup = proj / '.install' / 'managed.env.pre-0.8.0'
    assert backup.read_text() == OLD_MANAGED_070
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600


def test_the_refusal_reads_managed_env_too(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    (proj / '.install' / 'managed.env').write_text('OP_TRITON_PRELOAD=a\nSEGMENTER_INSTANCES=1\n')
    done = _bash(f'source "{LIB}/retired_env.sh"; refuse_retired_env "{proj}/.env"')
    assert done.returncode == 2
    assert 'OP_TRITON_PRELOAD' in done.stderr
    assert 'SEGMENTER_INSTANCES' in done.stderr
    assert 'managed.env' in done.stderr


def test_a_renamed_computed_value_is_not_kept_as_a_person_override(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    (proj / '.env').write_text(OLD_ENV + 'OP_TRITON_PRELOAD=yolo_a,yolo_b\n')
    (proj / '.install' / 'managed.env').write_text(OLD_MANAGED_070)
    done = _upgrade(proj)
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'OP_MODEL_PRELOAD' not in _names(proj / '.env')
    assert 'your own value of OP_MODEL_PRELOAD' not in done.stdout
    assert _names(proj / '.install' / 'managed.env')['OP_MODEL_PRELOAD'] == 'yolo_a,yolo_b'


def test_a_renamed_value_a_person_changed_stays_theirs(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    (proj / '.env').write_text(OLD_ENV + 'OP_TRITON_PRELOAD=only_mine\n')
    (proj / '.install' / 'managed.env').write_text(OLD_MANAGED_070)
    assert _upgrade(proj).returncode == 0
    assert _names(proj / '.env')['OP_MODEL_PRELOAD'] == 'only_mine'


def test_a_person_value_equal_to_the_070_default_stays_when_managed_env_differs(
    tmp_path: Path,
) -> None:
    """0.7.0 kept an installed .env value on a re-run, so a person's `standard` beat the installer's `full`."""
    proj = _project(tmp_path)
    (proj / '.env').write_text('GPU_PROFILE=standard\nEVALUATOR_GPU_ID=0\nAPI_WORKERS=8\n')
    (proj / '.install' / 'managed.env').write_text(
        'GPU_PROFILE=full\nEVALUATOR_GPU_ID=2\nAPI_WORKERS=8\n'
    )
    assert _upgrade(proj).returncode == 0
    kept = _names(proj / '.env')
    assert kept['GPU_PROFILE'] == 'standard'
    assert kept['EVALUATOR_GPU_ID'] == '0'
    assert 'API_WORKERS' not in kept  # the default, and managed.env holds the same: nothing to keep


def test_the_rewrite_runs_once_by_its_marker_not_by_the_first_line(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    assert _generate(proj).returncode == 0
    assert (proj / '.install' / 'env-rewritten-0.8.0').is_file()
    edited = '# a new first line\n' + (proj / '.env').read_text() + '# my note\nAPI_WORKERS=4\n'
    (proj / '.env').write_text(edited)
    assert _generate(proj).returncode == 0
    assert (proj / '.env').read_text() == edited


def test_a_created_env_is_marked_and_never_rewritten(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    (proj / '.env').unlink()
    assert _generate(proj).returncode == 0
    edited = '# changed header\n' + (proj / '.env').read_text() + 'API_WORKERS=4\n'
    (proj / '.env').write_text(edited)
    assert _generate(proj).returncode == 0
    assert (proj / '.env').read_text() == edited


def test_a_rewrite_without_a_marker_always_leaves_a_backup_of_what_it_replaced(
    tmp_path: Path,
) -> None:
    proj = _project(tmp_path)
    assert _generate(proj).returncode == 0
    (proj / '.install' / 'env-rewritten-0.8.0').unlink()
    again = (proj / '.env').read_text() + 'MY_LATER_SETTING=1\n'
    (proj / '.env').write_text(again)
    assert _generate(proj).returncode == 0
    backups = [p for p in proj.glob('.env.pre-0.8.0.*') if p.read_text() == again]
    assert len(backups) == 1
    assert stat.S_IMODE(backups[0].stat().st_mode) == 0o600
