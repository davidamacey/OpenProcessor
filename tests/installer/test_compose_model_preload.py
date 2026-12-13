"""Faces off and the encoder choice keep the models an install never calls out of the engine's preload list,
without an overlay file.

``compose_model_preload`` (scripts/lib/compose_files.sh) derives the value of ``OP_MODEL_PRELOAD``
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
from compose._helpers import REPO_ROOT, ComposeLoader, default_model_preload

from src.config.faces import FRAME_ENGINE_FACE_MODELS


if TYPE_CHECKING:
    from pathlib import Path


MOBILECLIP_MODELS = ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder']
PE_MODELS = ['pe_image_encoder', 'pe_crop_encoder', 'pe_text_encoder']
EXPRESSION_MODELS = {'facemesh_v2', 'blendshape_v2'}
FACE_MODELS = {
    'scrfd_10g_bnkps',
    'arcface_w600k_r50',
    'scrfd_10g_bnkps_uint8',
    'arcface_w600k_r50_uint8',
} | EXPRESSION_MODELS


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
    done = _bash('compose_model_preload "$1"', str(_install(tmp_path, lines)))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().split(',') if done.stdout.strip() else []


def _without(models: list[str], *dropped: list[str] | set[str]) -> list[str]:
    left_out = {m for group in dropped for m in group}
    return [m for m in models if m not in left_out]


@pytest.mark.parametrize('faces', ['false', 'FALSE', 'off', '0', 'no'])
def test_faces_off_drops_exactly_the_face_models_from_the_default_list(
    tmp_path: Path, faces: str
) -> None:
    default = default_model_preload()
    assert set(default) & FACE_MODELS == FRAME_ENGINE_FACE_MODELS | EXPRESSION_MODELS, (
        'the default list preloads the frame engine face builds and the face landmarker only'
    )
    assert _derived(tmp_path, [f'OP_FACES_ENABLED={faces}']) == _without(
        default, FACE_MODELS, MOBILECLIP_MODELS
    )


@pytest.mark.parametrize('lines', [[], ['OP_FACES_ENABLED=true'], ['OP_CORE_ENCODER=pe']])
def test_the_default_encoder_preloads_the_pe_family_and_leaves_mobileclip_to_load_on_demand(
    tmp_path: Path, lines: list[str]
) -> None:
    assert _derived(tmp_path, lines) == _without(default_model_preload(), MOBILECLIP_MODELS)


def test_a_mobileclip_install_with_workspaces_keeps_both_families_resident(tmp_path: Path) -> None:
    """Workspaces are PE only, so PE stays preloaded beside the MobileCLIP library encoder."""
    assert _derived(tmp_path, ['OP_CORE_ENCODER=mobileclip', 'OP_TIERS=core,curation']) == []
    assert _derived(tmp_path, ['OP_CORE_ENCODER=mobileclip']) == [], 'no recorded tiers: unmanaged'


def test_a_mobileclip_install_without_workspaces_leaves_pe_to_load_on_demand(
    tmp_path: Path,
) -> None:
    lines = ['OP_CORE_ENCODER=MobileCLIP', 'OP_TIERS=core,cropwright']
    assert _derived(tmp_path, lines) == _without(default_model_preload(), PE_MODELS)


def test_a_core_encoder_that_is_neither_is_left_to_the_api_to_refuse(tmp_path: Path) -> None:
    assert _derived(tmp_path, ['OP_CORE_ENCODER=clip']) == []


def test_the_other_family_is_the_only_thing_dropped_besides_the_face_models(tmp_path: Path) -> None:
    lines = ['OP_CORE_ENCODER=mobileclip', 'OP_TIERS=core', 'OP_FACES_ENABLED=false']
    assert _derived(tmp_path, lines) == _without(default_model_preload(), PE_MODELS, FACE_MODELS)


def test_an_explicit_list_in_env_or_in_the_shell_wins_over_faces_off(tmp_path: Path) -> None:
    in_env = _install(tmp_path, ['OP_FACES_ENABLED=false', 'OP_MODEL_PRELOAD=a,b'])
    assert _bash('compose_model_preload "$1"', str(in_env)).stdout == ''
    in_shell = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    done = _bash('compose_model_preload "$1"', str(in_shell), env={'OP_MODEL_PRELOAD': 'c'})
    assert done.stdout == ''


def test_a_compose_file_without_the_default_prints_nothing(tmp_path: Path) -> None:
    inst = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    (inst / 'docker-compose.yml').write_text('services: {}\n')
    assert _bash('compose_model_preload "$1"', str(inst)).stdout == ''


def test_compose_file_args_exports_the_list_and_adds_no_overlay_file(tmp_path: Path) -> None:
    inst = _install(tmp_path, ['OP_FACES_ENABLED=false'])
    done = _bash(
        'compose_file_args "$1"; echo "$OP_MODEL_PRELOAD"; echo "${COMPOSE_FILE_ARGS[*]}"',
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
        'echo "[${OP_MODEL_PRELOAD:-}]"'
    )
    assert _bash(script, str(inst)).stdout.strip() == '[]'


def test_the_compose_default_is_parsed_from_the_service_environment() -> None:
    with (REPO_ROOT / 'docker-compose.yml').open() as fh:
        env = yaml.load(fh, Loader=ComposeLoader)['services']['frame-engine']['environment']
    assert sum(e.startswith('OP_FRAME_ENGINE_PRELOAD=${OP_MODEL_PRELOAD:-') for e in env) == 1


def _repository(root: Path, model: str, *, weights: bool) -> None:
    """A model folder of the install's repository: its config, and a version folder when installed."""
    folder = root / 'models' / model
    folder.mkdir(parents=True)
    (folder / 'config.pbtxt').write_text(f'name: "{model}"\n')
    if weights:
        (folder / '1').mkdir()
        (folder / '1' / 'model.safetensors').write_bytes(b'x')


DETECTOR = 'plate_detector'


def test_the_plate_detector_with_no_weights_is_left_out_so_the_engine_still_starts(
    tmp_path: Path,
) -> None:
    """The detector is not published: an install that supplied none has its config but no weights, and the
    engine refuses to start with a preloaded model it cannot load."""
    install = _install(tmp_path, [])
    _repository(install, DETECTOR, weights=False)
    done = _bash('compose_model_preload "$1"', str(install))
    got = done.stdout.strip().split(',')
    assert DETECTOR not in got
    assert got == _without(default_model_preload(), MOBILECLIP_MODELS, {DETECTOR})


def test_the_plate_detector_with_weights_stays_in_the_list(tmp_path: Path) -> None:
    install = _install(tmp_path, [])
    _repository(install, DETECTOR, weights=True)
    assert DETECTOR in _derived(install, [])


def test_a_model_other_than_the_optional_one_is_never_dropped_for_missing_weights(
    tmp_path: Path,
) -> None:
    """Every other default model is published: its weights missing must stop the engine loudly."""
    install = _install(tmp_path, [])
    _repository(install, 'pe_image_encoder', weights=False)
    assert 'pe_image_encoder' in _derived(install, [])


LIBRARY_ONLY = ['OP_TIERS=core,cropwright,render', 'OP_MODEL_ON_DEMAND=true']


def test_a_library_only_install_preloads_the_active_text_tower_and_nothing_else(
    tmp_path: Path,
) -> None:
    """With no curation tier the models load on demand, so only the search text tower stays resident."""
    assert _derived(tmp_path, LIBRARY_ONLY) == ['pe_text_encoder']
    assert _derived(tmp_path, [*LIBRARY_ONLY, 'OP_CORE_ENCODER=pe']) == ['pe_text_encoder']


def test_a_mobileclip_library_preloads_the_mobileclip_text_tower(tmp_path: Path) -> None:
    lines = [*LIBRARY_ONLY, 'OP_CORE_ENCODER=mobileclip']
    assert _derived(tmp_path, lines) == ['mobileclip2_s2_text_encoder']


def test_the_curation_tier_keeps_the_default_list_whatever_the_residency(tmp_path: Path) -> None:
    lines = ['OP_TIERS=core,curation,cropwright', 'OP_MODEL_ON_DEMAND=true']
    assert _derived(tmp_path, lines) == _without(default_model_preload(), MOBILECLIP_MODELS)


def test_a_library_that_loads_nothing_on_demand_keeps_every_model_it_needs(tmp_path: Path) -> None:
    """A user who set OP_MODEL_ON_DEMAND=false keeps the list of the install's encoder: a model that is neither
    preloaded nor loadable on demand would be refused on its first call."""
    lines = ['OP_TIERS=core,cropwright,render', 'OP_MODEL_ON_DEMAND=false']
    assert _derived(tmp_path, lines) == _without(default_model_preload(), MOBILECLIP_MODELS)
    assert _derived(tmp_path, ['OP_TIERS=core,cropwright,render']) == _without(
        default_model_preload(), MOBILECLIP_MODELS
    )


def test_the_shell_value_of_on_demand_decides_before_the_env_file(tmp_path: Path) -> None:
    install = _install(tmp_path, ['OP_TIERS=core,cropwright', 'OP_MODEL_ON_DEMAND=false'])
    done = _bash('compose_model_preload "$1"', str(install), env={'OP_MODEL_ON_DEMAND': 'true'})
    assert done.stdout.strip() == 'pe_text_encoder'


def test_faces_off_changes_nothing_for_a_library_that_preloads_the_tower_only(
    tmp_path: Path,
) -> None:
    assert _derived(tmp_path, [*LIBRARY_ONLY, 'OP_FACES_ENABLED=false']) == ['pe_text_encoder']
