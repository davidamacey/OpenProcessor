"""Choosing a footprint from the host: the pure rules in scripts/lib/footprint.sh.

Plan section 7.2 (docs/design/deployment_profiles_plan.md): `auto` picks the largest footprint whose RAM
and free-VRAM floors the host holds; an explicit footprint below its floors is refused with a named
reason. The installer and the CLI both call these functions, so the rules exist once.
"""

from __future__ import annotations

import re

import pytest
from installer_harness import REPO_ROOT, run_bash

from src.config import footprint as fp


FOOT_SH = REPO_ROOT / 'scripts' / 'lib' / 'footprint.sh'


def _foot(call: str):
    return run_bash(f'source "{FOOT_SH}"; {call}')


@pytest.mark.parametrize(
    ('ram_mib', 'free_mib', 'chosen'),
    [
        (7168, 3277, 'tiny'),
        (15900, 3500, 'tiny'),
        (15900, 7400, 'small'),
        (64000, 5000, 'tiny'),
        (20000, 24000, 'small'),
        (31000, 14336, 'standard'),
        (65536, 49000, 'standard'),
    ],
)
def test_auto_picks_the_largest_footprint_the_host_holds(
    ram_mib: int, free_mib: int, chosen: str
) -> None:
    done = _foot(f'footprint_auto {ram_mib} {free_mib}')
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == chosen


@pytest.mark.parametrize(('ram_mib', 'free_mib'), [(7000, 24000), (65536, 3000), (0, 0)])
def test_auto_prints_nothing_when_even_tiny_does_not_fit(ram_mib: int, free_mib: int) -> None:
    done = _foot(f'footprint_auto {ram_mib} {free_mib}')
    assert done.returncode != 0
    assert done.stdout.strip() == ''


def test_auto_refuses_a_reading_that_is_not_a_number() -> None:
    assert _foot('footprint_auto lots 5000').returncode != 0
    assert _foot('footprint_auto 16000 plenty').returncode != 0


@pytest.mark.parametrize(
    ('name', 'ram_mib', 'free_mib', 'fits'),
    [
        ('tiny', 7168, 3277, True),
        ('tiny', 7167, 8000, False),
        ('tiny', 8000, 3276, False),
        ('small', 14336, 7168, True),
        ('small', 14335, 9000, False),
        ('small', 16000, 7167, False),
        ('standard', 28672, 8192, True),
        ('standard', 16000, 24000, False),
    ],
)
def test_a_footprint_fits_a_host_at_its_floors_and_not_below(
    name: str, ram_mib: int, free_mib: int, fits: bool
) -> None:
    done = _foot(f'footprint_fits {name} {ram_mib} {free_mib}')
    assert (done.returncode == 0) is fits, done.stdout
    if not fits:
        assert name in done.stdout
        assert re.search(r'GiB', done.stdout)


def test_the_refusal_names_the_short_resource() -> None:
    ram = _foot('footprint_fits small 8000 9000').stdout
    assert re.search(r'\bRAM\b', ram)
    assert 'VRAM' not in ram
    vram = _foot('footprint_fits small 16000 4000').stdout
    assert 'VRAM' in vram
    assert not re.search(r'\bRAM\b', vram)


def test_an_unknown_footprint_does_not_fit_anything() -> None:
    assert _foot('footprint_fits huge 99999 99999').returncode != 0


# Table keys that are read by the installer, never written to .env.
NOT_ENV_KEYS = {
    'API_WORKERS_CAP',
    'API_WORKERS_CAP_HOME',
    'MIN_RAM_MIB',
    'MIN_FREE_VRAM_MIB',
    'AUTO_MIN_FREE_VRAM_MIB',
    'OP_DEFAULT_TIERS',
}


def _env_lines(name: str, free_gb: int, layout: str = '') -> dict[str, str]:
    done = _foot(f'footprint_env_lines {name} {free_gb * 1024} {layout}')
    assert done.returncode == 0, done.stderr
    return dict(ln.split('=', 1) for ln in done.stdout.splitlines())


@pytest.mark.parametrize('name', ['tiny', 'small'])
def test_a_home_footprint_writes_its_whole_table_into_the_env(name: str) -> None:
    lines = _env_lines(name, 12)
    assert lines['OP_FOOTPRINT'] == name
    for key in fp.TABLE:
        cell = fp.value(name, key)
        if key in NOT_ENV_KEYS or not cell:
            assert key not in lines, key
        else:
            assert lines[key] == cell, key


def test_the_env_lines_carry_the_preload_list_of_the_card() -> None:
    assert _env_lines('tiny', 4)['OP_MODEL_PRELOAD'] == 'yolov11_small_trt_end2end,pe_image_encoder'
    assert 'paddleocr_det_trt_uint8' in _env_lines('small', 12)['OP_MODEL_PRELOAD']
    assert 'paddleocr_det_trt_uint8' not in _env_lines('small', 8)['OP_MODEL_PRELOAD']


def test_standard_writes_only_its_name_because_the_host_sizing_and_compose_defaults_are_its_table() -> (
    None
):
    assert _env_lines('standard', 24) == {'OP_FOOTPRINT': 'standard'}
    assert _env_lines('standard', 24, 'scale') == {'OP_FOOTPRINT': 'standard'}


def test_standard_on_home_writes_its_home_cells_and_nothing_else() -> None:
    """A home install on a standard host is not sized as tiny (plan 07 section 5)."""
    lines = _env_lines('standard', 24, 'home')
    assert lines == {
        'OP_FOOTPRINT': 'standard',
        **{
            key: fp.value('standard', key)
            for key in fp.TABLE
            if key.startswith('OP_HOME_') and fp.value('standard', key)
        },
    }
    assert lines['OP_HOME_APP_MEM_LIMIT'] == '12g'


@pytest.mark.parametrize('name', ['tiny', 'small'])
def test_a_scale_layout_writes_no_home_cell_and_is_refused_below_standard(name: str) -> None:
    assert _foot(f'footprint_env_lines {name} 12288 scale').returncode != 0
    assert not [k for k in _env_lines('standard', 24, 'scale') if k.startswith('OP_HOME_')]


def test_every_table_key_is_written_or_listed_as_not_written() -> None:
    sh = FOOT_SH.read_text()
    keys = re.search(r'FOOTPRINT_ENV_KEYS=\(([^)]*)\)', sh, re.S)
    assert keys
    listed = set(keys.group(1).split())
    assert listed | NOT_ENV_KEYS == set(fp.TABLE)
    assert not listed & NOT_ENV_KEYS


# --- residency of a library-only install (library GPU memory plan, mechanism 1) -------------------------


def _residency(tiers: str) -> dict[str, str]:
    done = _foot(f'residency_lines "{tiers}"')
    assert done.returncode == 0, done.stderr
    return dict(ln.split('=', 1) for ln in done.stdout.splitlines())


@pytest.mark.parametrize(
    'tiers', ['core', 'core,cropwright,render', 'core cropwright render', 'core,vlm']
)
def test_no_curation_tier_means_models_load_on_demand_and_unload_when_idle(tiers: str) -> None:
    assert _residency(tiers) == {'OP_MODEL_ON_DEMAND': 'true', 'OP_MODEL_IDLE_UNLOAD_S': '300'}


@pytest.mark.parametrize('tiers', ['core,curation', 'core curation cropwright', 'curation', ''])
def test_the_curation_tier_or_no_recorded_tiers_leaves_the_footprint_cells_alone(
    tiers: str,
) -> None:
    assert _residency(tiers) == {}


@pytest.mark.parametrize('tiers', ['core,cropwright', 'core,curation'])
def test_the_python_twin_gives_the_same_lines(tiers: str) -> None:
    assert fp.residency_for(tiers) == _residency(tiers)


def test_a_tier_that_only_contains_the_word_curation_is_not_the_curation_tier() -> None:
    assert _residency('core,curation_extra') == _residency('core')
