"""Faces off keeps the face models out of Triton's preload list without an overlay file.

``compose_triton_preload`` (scripts/lib/compose_files.sh) derives the value of ``OP_TRITON_PRELOAD``
for an install whose ``.env`` has none; ``compose_file_args`` exports it, so the CLI, the installer and
``scripts/setup.sh`` pass it to Compose, which reads the shell's value before ``.env``
(https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence/).
"""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
import yaml
from compose._helpers import REPO_ROOT, ComposeLoader, default_triton_preload

from src.config.faces import FRAME_ENGINE_FACE_MODELS


if TYPE_CHECKING:
    from pathlib import Path


FACE_MODELS = {
    'scrfd_10g_bnkps',
    'arcface_w600k_r50',
    'scrfd_10g_bnkps_uint8',
    'arcface_w600k_r50_uint8',
}


def _install(tmp_path: Path, env_lines: list[str]) -> Path:
    shutil.copy(REPO_ROOT / 'docker-compose.yml', tmp_path / 'docker-compose.yml')
    (tmp_path / '.env').write_text('\n'.join(env_lines) + '\n')
    return tmp_path


def _bash(
    script: str, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', f'source scripts/lib/compose_files.sh; {script}', 'x', *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env={'PATH': '/usr/bin:/bin', **(env or {})},
    )


@pytest.mark.parametrize('faces', ['false', 'FALSE', 'off', '0', 'no'])
def test_faces_off_drops_exactly_the_face_models_from_the_default_list(
    tmp_path: Path, faces: str
) -> None:
    inst = _install(tmp_path, [f'OP_FACES_ENABLED={faces}'])
    done = _bash('compose_triton_preload "$1"', str(inst))
    assert done.returncode == 0, done.stderr
    default = default_triton_preload()
    assert set(default) & FACE_MODELS == FRAME_ENGINE_FACE_MODELS, (
        'the default list preloads the frame engine face builds only'
    )
    assert done.stdout.strip().split(',') == [m for m in default if m not in FACE_MODELS]


@pytest.mark.parametrize('lines', [[], ['OP_FACES_ENABLED=true'], ['OP_FACES_ENABLED=']])
def test_faces_on_leaves_the_compose_default_alone(tmp_path: Path, lines: list[str]) -> None:
    done = _bash('compose_triton_preload "$1"', str(_install(tmp_path, lines)))
    assert (done.returncode, done.stdout) == (0, '')


def test_an_explicit_list_in_env_or_in_the_shell_wins_over_faces_off(tmp_path: Path) -> None:
    in_env = _install(tmp_path, ['OP_FACES_ENABLED=false', 'OP_TRITON_PRELOAD=a,b'])
    assert _bash('compose_triton_preload "$1"', str(in_env)).stdout == ''
    in_shell = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    done = _bash('compose_triton_preload "$1"', str(in_shell), env={'OP_TRITON_PRELOAD': 'c'})
    assert done.stdout == ''


def test_a_compose_file_without_the_default_prints_nothing(tmp_path: Path) -> None:
    inst = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    (inst / 'docker-compose.yml').write_text('services: {}\n')
    assert _bash('compose_triton_preload "$1"', str(inst)).stdout == ''


def test_compose_file_args_exports_the_list_and_adds_no_overlay_file(tmp_path: Path) -> None:
    inst = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    done = _bash(
        'compose_file_args "$1"; echo "$OP_TRITON_PRELOAD"; echo "${COMPOSE_FILE_ARGS[*]}"',
        str(inst),
    )
    assert done.returncode == 0, done.stderr
    preload, files = done.stdout.splitlines()
    assert not FACE_MODELS & set(preload.split(','))
    assert files == f'-f {inst}/docker-compose.yml'


def test_a_value_it_exported_earlier_is_dropped_when_faces_come_back_on(tmp_path: Path) -> None:
    inst = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    script = (
        'compose_file_args "$1"; sed -i "s/=false/=true/" "$1/.env"; compose_file_args "$1"; '
        'echo "[${OP_TRITON_PRELOAD:-}]"'
    )
    assert _bash(script, str(inst)).stdout.strip() == '[]'


def test_the_compose_default_is_parsed_from_the_service_environment() -> None:
    with (REPO_ROOT / 'docker-compose.yml').open() as fh:
        env = yaml.load(fh, Loader=ComposeLoader)['services']['triton-server']['environment']
    assert sum(e.startswith('OP_TRITON_PRELOAD=${OP_TRITON_PRELOAD:-') for e in env) == 1
