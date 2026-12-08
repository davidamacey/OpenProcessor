"""Faces off and the encoder choice keep the models an install never calls out of Triton's preload list,
without an overlay file.

``compose_triton_preload`` (scripts/lib/compose_files.sh) derives the value of ``OP_TRITON_PRELOAD``
for an install whose ``.env`` has none: the compose default without the face models (faces off) and without
the embedding family ``OP_CORE_ENCODER`` does not name, which loads on demand
(``src/clients/model_residency.py``). ``compose_file_args`` exports it, so the CLI, the installer and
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


MOBILECLIP_MODELS = ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder']
PE_MODELS = ['pe_image_encoder', 'pe_crop_encoder', 'pe_text_encoder']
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


def _derived(tmp_path: Path, lines: list[str]) -> list[str]:
    done = _bash('compose_triton_preload "$1"', str(_install(tmp_path, lines)))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().split(',') if done.stdout.strip() else []


def _without(models: list[str], *dropped: list[str] | set[str]) -> list[str]:
    left_out = {m for group in dropped for m in group}
    return [m for m in models if m not in left_out]


@pytest.mark.parametrize('faces', ['false', 'FALSE', 'off', '0', 'no'])
def test_faces_off_drops_exactly_the_face_models_from_the_default_list(
    tmp_path: Path, faces: str
) -> None:
    default = default_triton_preload()
    assert set(default) & FACE_MODELS == FRAME_ENGINE_FACE_MODELS, (
        'the default list preloads the frame engine face builds only'
    )
    assert _derived(tmp_path, [f'OP_FACES_ENABLED={faces}']) == _without(
        default, FACE_MODELS, MOBILECLIP_MODELS
    )


@pytest.mark.parametrize('lines', [[], ['OP_FACES_ENABLED=true'], ['OP_CORE_ENCODER=pe']])
def test_the_default_encoder_preloads_the_pe_family_and_leaves_mobileclip_to_load_on_demand(
    tmp_path: Path, lines: list[str]
) -> None:
    assert _derived(tmp_path, lines) == _without(default_triton_preload(), MOBILECLIP_MODELS)


def test_a_mobileclip_install_with_workspaces_keeps_both_families_resident(tmp_path: Path) -> None:
    """Workspaces are PE only, so PE stays preloaded beside the MobileCLIP library encoder."""
    assert _derived(tmp_path, ['OP_CORE_ENCODER=mobileclip', 'OP_TIERS=core,curation']) == []
    assert _derived(tmp_path, ['OP_CORE_ENCODER=mobileclip']) == [], 'no recorded tiers: unmanaged'


def test_a_mobileclip_install_without_workspaces_leaves_pe_to_load_on_demand(
    tmp_path: Path,
) -> None:
    lines = ['OP_CORE_ENCODER=MobileCLIP', 'OP_TIERS=core,cropwright']
    assert _derived(tmp_path, lines) == _without(default_triton_preload(), PE_MODELS)


def test_a_core_encoder_that_is_neither_is_left_to_the_api_to_refuse(tmp_path: Path) -> None:
    assert _derived(tmp_path, ['OP_CORE_ENCODER=clip']) == []


def test_the_other_family_is_the_only_thing_dropped_besides_the_face_models(tmp_path: Path) -> None:
    lines = ['OP_CORE_ENCODER=mobileclip', 'OP_TIERS=core', 'OP_FACES_ENABLED=false']
    assert _derived(tmp_path, lines) == _without(default_triton_preload(), PE_MODELS, FACE_MODELS)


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


def test_a_value_it_exported_earlier_is_dropped_when_nothing_is_left_out_any_more(
    tmp_path: Path,
) -> None:
    inst = _install(tmp_path, ['OP_FACES_ENABLED=false', 'OP_CORE_ENCODER=mobileclip'])
    script = (
        'compose_file_args "$1"; sed -i "s/=false/=true/" "$1/.env"; compose_file_args "$1"; '
        'echo "[${OP_TRITON_PRELOAD:-}]"'
    )
    assert _bash(script, str(inst)).stdout.strip() == '[]'


def test_the_compose_default_is_parsed_from_the_service_environment() -> None:
    with (REPO_ROOT / 'docker-compose.yml').open() as fh:
        env = yaml.load(fh, Loader=ComposeLoader)['services']['triton-server']['environment']
    assert sum(e.startswith('OP_TRITON_PRELOAD=${OP_TRITON_PRELOAD:-') for e in env) == 1
