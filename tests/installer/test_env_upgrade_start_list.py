"""A person's 0.7.0 start list still starts the 0.8.0 engine.

0.7.0's Triton start script trimmed spaces and skipped empty items, and its server went on past a model it
could not load. The 0.8.0 frame engine refuses to start on an empty or repeated item (``read_preload``,
engine/crates/frame_engine/src/models/config.rs) and on the first model it cannot load
(``NativeRepository::preload``), so the upgrade tidies the list and takes out the names with no installed weights.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT, add_release, install


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib'
YOLO = 'yolov11_small_trt_end2end'
CLIP = 'mobileclip2_s2_image_encoder'


def _upgrade_env(tmp_path: Path, value: str) -> tuple[str, str]:
    """The ``.env`` line a 0.7.0 ``OP_TRITON_PRELOAD=value`` becomes, and the upgrade's output."""
    env = tmp_path / '.env'
    env.write_text(f'OP_TRITON_PRELOAD={value}\n')
    done = subprocess.run(
        [
            'bash', '-c',
            (f'source {LIB}/bind_dirs.sh; source {LIB}/retired_env.sh; source {LIB}/model_renames.sh; '
             'migrate_retired_env "$1" && migrate_model_renames "$2"'),
            'x', str(env), str(tmp_path),
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    lines = [ln for ln in env.read_text().splitlines() if ln.startswith('OP_MODEL_PRELOAD=')]
    assert len(lines) == 1, env.read_text()
    return lines[0].removeprefix('OP_MODEL_PRELOAD='), done.stderr


@pytest.mark.parametrize(
    ('old', 'new'),
    [
        (f'{YOLO},', YOLO),
        (f'{YOLO},,pe_image_encoder', f'{YOLO},pe_image_encoder'),
        (f'{YOLO},pe_image_encoder,{YOLO}', f'{YOLO},pe_image_encoder'),
        (f' {YOLO} , pe_image_encoder ', f'{YOLO},pe_image_encoder'),
        (f'"{YOLO}, {YOLO},"', f'"{YOLO}"'),
        (f'{YOLO},pe_image_encoder # mine', f'{YOLO},pe_image_encoder'),
        (f'{YOLO}, identity_text_detector', f'{YOLO},plate_detector'),
        ('identity_text_detector,plate_detector', 'plate_detector'),
    ],
    ids=[
        'trailing-comma', 'empty-item', 'repeated', 'spaces', 'quoted', 'comment',
        'space-before-a-plate-name', 'rename-makes-a-repeat',
    ],
)  # fmt: skip
def test_a_list_0_7_0_accepted_is_one_the_engine_accepts(
    tmp_path: Path, old: str, new: str
) -> None:
    value, _ = _upgrade_env(tmp_path, old)
    assert value == new


def test_a_clean_list_is_renamed_without_a_word_about_tidying(tmp_path: Path) -> None:
    value, said = _upgrade_env(tmp_path, f'{YOLO},pe_image_encoder')
    assert value == f'{YOLO},pe_image_encoder'
    assert 'tidied' not in said


def _weights(root: Path, name: str, *files: str) -> None:
    folder = root / 'models' / name
    (folder / '1').mkdir(parents=True, exist_ok=True)
    (folder / 'config.pbtxt').write_text('name\n')
    for file in files:
        (folder / '1' / file).write_bytes(b'x')


PAIR = ('model.json', 'model.safetensors')


def _trim(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            'bash', '-c',
            (f'source {LIB}/model_setup.sh; source {LIB}/legacy_models.sh; '
             'legacy_models_preload_trim "$1"; echo "dropped=$LEGACY_PRELOAD_DROPPED"'),
            'x', str(root),
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip


def test_names_with_no_installed_weights_leave_the_list_and_are_named(tmp_path: Path) -> None:
    _weights(tmp_path, YOLO, *PAIR)
    _weights(tmp_path, CLIP, 'model.plan')
    _weights(tmp_path, 'plate_detector')
    env = tmp_path / '.env'
    original = f'OP_FOO=1\nOP_MODEL_PRELOAD={YOLO},{CLIP},plate_detector,never_there\nOP_BAR=2\n'
    env.write_text(original)
    done = _trim(tmp_path)
    assert done.returncode == 0, done.stderr
    assert env.read_text() == f'OP_FOO=1\nOP_MODEL_PRELOAD={YOLO}\nOP_BAR=2\n'
    assert f'dropped={CLIP}, plate_detector, never_there' in done.stdout
    assert f'{CLIP}, plate_detector, never_there' in done.stderr
    assert 'loads on first use once installed' in done.stderr
    assert (tmp_path / '.env.pre-0.8.0').read_text() == original


def test_a_list_with_nothing_left_is_removed_so_the_installer_value_applies(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text(f'OP_FOO=1\nOP_MODEL_PRELOAD="{CLIP}"\n')
    assert _trim(tmp_path).returncode == 0
    assert env.read_text() == 'OP_FOO=1\n'


def test_a_converted_detector_goes_back_even_when_the_trim_emptied_the_list(tmp_path: Path) -> None:
    _weights(tmp_path, 'car', 'model.plan')
    env = tmp_path / '.env'
    env.write_text(f'OP_FOO=1\nOP_MODEL_PRELOAD={CLIP},car\n')
    done = subprocess.run(
        [
            'bash', '-c',
            (f'source {LIB}/model_setup.sh; source {LIB}/legacy_models.sh; legacy_models_hold "$1"; '
             'legacy_models_preload_trim "$1"; _lm_edit_preload "$1" add car'),
            'x', str(tmp_path),
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert env.read_text() == 'OP_FOO=1\nOP_MODEL_PRELOAD=car\n'


@pytest.mark.parametrize(
    'line',
    [f'OP_MODEL_PRELOAD="{YOLO}"\n', f'OP_MODEL_PRELOAD= {YOLO} \n', 'OP_FOO=1\n'],
    ids=['quoted', 'spaces', 'no-list'],
)
def test_a_list_that_loads_is_left_as_it_is(tmp_path: Path, line: str) -> None:
    _weights(tmp_path, YOLO, *PAIR)
    env = tmp_path / '.env'
    env.write_text(line)
    done = _trim(tmp_path)
    assert done.returncode == 0, done.stderr
    assert 'dropped=\n' in done.stdout
    assert env.read_text() == line
    assert not (tmp_path / '.env.pre-0.8.0').exists()


def _models_install(tmp_path: Path, *, pending: bool, args: str = '') -> str:
    _weights(tmp_path, YOLO, *PAIR)
    (tmp_path / '.env').write_text(f'OP_MODEL_PRELOAD={YOLO},{CLIP}\n')
    (tmp_path / '.install').mkdir()
    record = '  "upgrade_backup": "backups/x",\n' if pending else ''
    (tmp_path / '.install' / 'state.json').write_text('{\n' + record + '  "groups": {}\n}\n')
    script = (
        f'source "{LIB}/model_setup.sh"; source "{LIB}/cli_core.sh"; PROJECT_DIR="{tmp_path}"; '
        f'SCRIPT_DIR="{REPO_ROOT}/scripts"; log_error() {{ :; }}; log_info() {{ :; }}; log_success() {{ :; }}; '
        'log_warn() { :; }; _env_value() { :; }; compose_python_service() { echo api-py; }; '
        'model_setup_run_groups() { :; }; _models_engines_verify() { :; }; '
        f'dc() {{ echo "$*: $(grep OP_MODEL_PRELOAD "$PROJECT_DIR/.env")" >> "{tmp_path}/calls"; }}; '
        f'cmd_models install {args}'
    )
    done = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, check=False, timeout=60
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return (tmp_path / 'calls').read_text().splitlines()[0]


def test_models_install_of_an_unfinished_upgrade_trims_before_the_engine_starts(
    tmp_path: Path,
) -> None:
    assert _models_install(tmp_path, pending=True) == f'up -d frame-engine: OP_MODEL_PRELOAD={YOLO}'


@pytest.mark.parametrize(
    ('pending', 'args'),
    [(False, ''), (True, '--only yolo')],
    ids=['no-upgrade', 'one-group'],
)
def test_models_install_leaves_the_list_alone_otherwise(
    tmp_path: Path, pending: bool, args: str
) -> None:
    first = _models_install(tmp_path, pending=pending, args=args)
    assert first.endswith(f'OP_MODEL_PRELOAD={YOLO},{CLIP}')


def test_the_upgrade_run_trims_the_list_before_it_starts_the_stack(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    add_release(shimmed, tmp_path, 'v9.9.10')
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    _weights(inst, YOLO, *PAIR)
    with (inst / '.env').open('a') as env:
        env.write(f'OP_MODEL_PRELOAD={YOLO},{CLIP}\n')
    done = install(shimmed, '--version', 'v9.9.10', '--yes')
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    lines = [
        ln for ln in (inst / '.env').read_text().splitlines() if ln.startswith('OP_MODEL_PRELOAD=')
    ]
    assert lines == [f'OP_MODEL_PRELOAD={YOLO}']
    assert f'not loaded at start: {CLIP}' in done.stdout
    assert 'loads on first use once installed' in done.stdout
