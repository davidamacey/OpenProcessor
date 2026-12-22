"""The one start list: the library ingest set where the engine card holds it, else the text tower alone.

``model_start_list`` (scripts/lib/model_groups.sh) is what the installer, the CLI and the Makefile pass to the
engine; ``model_sets.start_list`` is its Python twin, and the compose fallbacks are its answer for the default
encoder on a large card.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
import yaml
from compose._helpers import REPO_ROOT, ComposeLoader, default_model_preload

from src.domain import model_sets


if TYPE_CHECKING:
    from pathlib import Path


#: A 12 GB card with a display on it, and an 8 GB card: free MiB.
FREE_12_GB, FREE_8_GB = 12206, 8000

NINE = [
    'yolo26_small_trt',
    'scrfd_10g_bnkps_uint8',
    'arcface_w600k_r50_uint8',
    'facemesh_v2',
    'blendshape_v2',
    'paddleocr_det_trt_uint8',
    'paddleocr_rec_trt_uint8',
    'pe_image_encoder',
    'pe_text_encoder',
]
NEVER_STARTED = {
    'plate_detector',
    'plate_reader',
    'pe_crop_encoder',
    'yolov11_small_trt_end2end',
}


def _bash(script: str, *args: str) -> str:
    done = subprocess.run(
        ['bash', '-c', script, 'x', *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env={'PATH': '/usr/bin:/bin'},
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _start_list(encoder: str, faces: str, free_mib: int) -> list[str]:
    out = _bash(
        'source scripts/lib/model_groups.sh; model_start_list "$1" "$2" "$3"',
        encoder,
        faces,
        str(free_mib),
    )
    return out.split(',') if out else []


def test_a_12_gb_card_starts_with_the_library_ingest_set() -> None:
    assert _start_list('pe', 'true', FREE_12_GB) == NINE


def test_an_8_gb_card_starts_with_the_text_tower_alone() -> None:
    assert _start_list('pe', 'true', FREE_8_GB) == ['pe_text_encoder']
    assert _start_list('mobileclip', 'true', FREE_8_GB) == ['mobileclip2_s2_text_encoder']


def test_mobileclip_names_no_pe_model() -> None:
    listed = _start_list('mobileclip', 'true', FREE_12_GB)
    assert [m for m in listed if m.startswith('pe_')] == []
    assert listed[-2:] == ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder']


def test_faces_off_leaves_out_the_face_and_expression_models() -> None:
    faces = {'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8', 'facemesh_v2', 'blendshape_v2'}
    assert _start_list('pe', 'false', FREE_12_GB) == [m for m in NINE if m not in faces]


@pytest.mark.parametrize('encoder', ['pe', 'mobileclip'])
@pytest.mark.parametrize('faces', ['true', 'false'])
@pytest.mark.parametrize('free', [FREE_8_GB, 11263, 11264, FREE_12_GB, 49140])
def test_the_shell_list_and_the_python_list_are_one(
    encoder: model_sets.EncoderFamily, faces: str, free: int
) -> None:
    listed = _start_list(encoder, faces, free)
    assert listed == list(
        model_sets.start_list(encoder=encoder, faces=faces == 'true', free_mib=free)
    )
    assert not NEVER_STARTED & set(listed)


def test_the_compose_fallback_is_the_list_of_the_default_encoder_on_a_large_card() -> None:
    assert default_model_preload() == _start_list('pe', 'true', FREE_12_GB)


def test_the_real_engine_overlay_falls_back_to_the_same_list() -> None:
    overlay = yaml.load(
        (REPO_ROOT / 'docker/test/compose.real-engine.yml').read_text(encoding='utf-8'),
        Loader=ComposeLoader,
    )
    value = overlay['services']['frame-engine']['environment']['OP_FRAME_ENGINE_PRELOAD']
    listed = value.removeprefix('${OP_MODEL_PRELOAD:-').removesuffix('}').split(',')
    assert listed == _start_list('pe', 'true', FREE_12_GB)


@pytest.mark.parametrize(
    'tiers',
    ['core,cropwright,render', 'core,curation,vlm,trainer', ''],
    ids=['library', 'all', 'none'],
)
def test_every_tier_set_starts_with_the_same_list(tmp_path: Path, tiers: str) -> None:
    """A library-only install on a large card starts with the set too: what it idles away is the footprint's."""
    shutil.copy(REPO_ROOT / 'docker-compose.yml', tmp_path / 'docker-compose.yml')
    (tmp_path / '.env').write_text(f'OP_TIERS={tiers}\n')
    derived = _bash(
        'source scripts/lib/compose_files.sh; compose_model_preload "$1"', str(tmp_path)
    )
    assert (derived.split(',') if derived else default_model_preload()) == NINE


def test_an_install_with_faces_off_on_the_other_encoder_gets_its_own_list(tmp_path: Path) -> None:
    shutil.copy(REPO_ROOT / 'docker-compose.yml', tmp_path / 'docker-compose.yml')
    (tmp_path / '.env').write_text('OP_CORE_ENCODER=mobileclip\nOP_FACES_ENABLED=false\n')
    derived = _bash(
        'source scripts/lib/compose_files.sh; compose_model_preload "$1"', str(tmp_path)
    )
    assert derived.split(',') == _start_list('mobileclip', 'false', FREE_12_GB)
