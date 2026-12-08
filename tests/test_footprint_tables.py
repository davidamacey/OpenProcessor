"""The footprint value table: bash equals Python, and every place that holds a value of it agrees.

``scripts/lib/footprint.sh`` (installer, CLI) and ``src/config/footprint.py`` hold one table. Where the
compose file, ``env.template`` or a release list repeats a value or a file name of it, this test keeps them
equal (docs/design/deployment_profiles_plan.md sections 5.3 and 7.1).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from compose._helpers import default_triton_preload

from src.config import footprint as fp
from src.config.env import EnvError


REPO_ROOT = Path(__file__).resolve().parents[1]
FOOT_SH = REPO_ROOT / 'scripts/lib/footprint.sh'
SIZING_SH = REPO_ROOT / 'scripts/lib/host_sizing.sh'
COMPOSE = (REPO_ROOT / 'docker-compose.yml').read_text()


def _bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', **env},
        timeout=60,
    )


def _shell_value(footprint: str, key: str) -> str:
    result = _bash(f'source "{FOOT_SH}"; footprint_value {footprint} {key}')
    assert result.returncode == 0, result.stderr
    return result.stdout.rstrip('\n')


def test_the_bash_keys_are_the_python_keys() -> None:
    keys = set(re.findall(r'^\s+([A-Z][A-Z0-9_]+)\) echo', FOOT_SH.read_text(), re.MULTILINE))
    assert keys == set(fp.TABLE)


@pytest.mark.parametrize('footprint', fp.FOOTPRINTS)
def test_every_cell_is_equal_in_bash_and_python(footprint: str) -> None:
    for key in fp.TABLE:
        assert _shell_value(footprint, key) == fp.value(footprint, key), (footprint, key)


def test_bash_refuses_an_unknown_footprint_or_key() -> None:
    assert _bash(f'source "{FOOT_SH}"; footprint_value huge API_WORKERS_CAP').returncode != 0
    assert _bash(f'source "{FOOT_SH}"; footprint_value tiny NOPE').returncode != 0
    with pytest.raises(ValueError, match='unknown footprint'):
        fp.value('huge', 'API_WORKERS_CAP')


def _shell(call: str) -> subprocess.CompletedProcess[str]:
    return _bash(f'source "{FOOT_SH}"; {call}')


@pytest.mark.parametrize(
    ('footprint', 'free_gb', 'profile'),
    [
        ('tiny', 3, 'micro'),
        ('tiny', 24, 'micro'),
        ('small', 8, 'minimal'),
        ('small', 11, 'minimal'),
        ('small', 12, 'small'),
        ('small', 24, 'small'),
        ('standard', 24, ''),
    ],
)
def test_gpu_profile_follows_the_table_of_plan_section_4(
    footprint: str, free_gb: int, profile: str
) -> None:
    result = _shell(f'footprint_gpu_profile {footprint} {free_gb}')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == profile


def test_a_card_under_8_gb_is_refused_for_small_and_junk_is_refused() -> None:
    assert _shell('footprint_gpu_profile small 7').returncode != 0
    assert _shell('footprint_gpu_profile huge 12').returncode != 0
    assert _shell('footprint_gpu_profile small many').returncode != 0
    assert _shell('footprint_preload huge 12').returncode != 0


def test_preload_lists_grow_with_the_footprint_and_standard_keeps_the_compose_list() -> None:
    tiny = _shell('footprint_preload tiny 4').stdout.strip().split(',')
    small8 = _shell('footprint_preload small 8').stdout.strip().split(',')
    small12 = _shell('footprint_preload small 12').stdout.strip().split(',')
    assert tiny == ['yolov11_small_trt_end2end', 'pe_image_encoder']
    assert set(tiny) < set(small8) < set(small12)
    assert {'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'} <= set(small12) - set(small8)
    assert _shell('footprint_preload standard 24').stdout.strip() == ''
    default = default_triton_preload()
    for model in small12:
        assert model in default


@pytest.mark.parametrize('footprint', fp.FOOTPRINTS)
@pytest.mark.parametrize('nproc', [1, 2, 4, 8, 32, 96])
def test_api_workers_is_min_of_nproc_and_the_cap_in_bash_and_python(
    footprint: str, nproc: int
) -> None:
    cap = int(fp.value(footprint, 'API_WORKERS_CAP'))
    result = _bash(
        f'source "{SIZING_SH}"; api_workers_for_host', OP_NPROC=str(nproc), OP_FOOTPRINT=footprint
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(min(nproc, cap))


def test_api_workers_standard_cap_is_todays_installer_value() -> None:
    # Held at 32 until lane 10's 8-versus-32 UI latency check (plan section 5.3); then the table, the
    # compose default and env.template move together to the measured cap.
    assert fp.value('standard', 'API_WORKERS_CAP') == '32'
    host = _bash(f'source "{SIZING_SH}"; api_workers_for_host', OP_NPROC='96')
    assert host.stdout.strip() == '32'


def test_compose_default_and_env_template_agree_on_api_workers() -> None:
    default = re.search(r'WEB_CONCURRENCY=\$\{API_WORKERS:-(\d+)\}', COMPOSE)
    template = re.search(r'^API_WORKERS=(\d+)$', (REPO_ROOT / 'env.template').read_text(), re.M)
    assert default
    assert template
    assert default.group(1) == template.group(1)


@pytest.mark.parametrize(
    'key',
    [
        'OP_PG_SHARED_BUFFERS',
        'OP_PG_MAX_CONNECTIONS',
        'OP_PG_MEM_LIMIT',
        'OP_PG_EFFECTIVE_CACHE_SIZE',
        'OP_PG_WORK_MEM',
        'OP_PG_MAINTENANCE_WORK_MEM',
        'OP_VALKEY_MAXMEMORY',
        'OP_VALKEY_MEM_LIMIT',
    ],
)
def test_standard_memory_values_are_the_compose_defaults(key: str) -> None:
    assert f'${{{key}:-{fp.value("standard", key)}}}' in COMPOSE


def test_footprint_is_read_from_the_environment_and_unknown_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_FOOTPRINT', raising=False)
    assert fp.footprint() == 'standard'
    monkeypatch.setenv('OP_FOOTPRINT', 'Tiny')
    assert fp.footprint() == 'tiny'
    monkeypatch.setenv('OP_FOOTPRINT', 'gigantic')
    with pytest.raises(EnvError, match='OP_FOOTPRINT'):
        fp.footprint()


def test_the_home_footprints_stage_only_where_the_plan_says() -> None:
    assert [fp.value(f, 'OP_STAGED_INGEST') for f in fp.FOOTPRINTS] == ['true', 'false', 'false']
    assert [fp.value(f, 'OP_TRITON_ON_DEMAND') for f in fp.FOOTPRINTS] == ['true', 'true', 'false']


def test_floors_rise_with_the_footprint() -> None:
    for key in ('MIN_RAM_MIB', 'MIN_FREE_VRAM_MIB', 'AUTO_MIN_FREE_VRAM_MIB'):
        cells = [int(fp.value(f, key)) for f in fp.FOOTPRINTS]
        assert cells == sorted(cells), key


@pytest.mark.parametrize('listing', ['release-manifest.txt', 'Dockerfile'])
def test_footprint_sh_ships_wherever_host_sizing_sh_does(listing: str) -> None:
    text = (REPO_ROOT / listing).read_text()
    assert text.count('scripts/lib/footprint.sh') == text.count('scripts/lib/host_sizing.sh') > 0
