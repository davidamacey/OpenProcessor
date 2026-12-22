"""The footprint value table: bash equals Python, and every place that holds a value of it agrees.

``scripts/lib/footprint.sh`` (installer, CLI) and ``src/config/footprint.py`` hold one table. Where the
compose file, the env catalog or a release list repeats a value or a file name of it, this test keeps them
equal (docs/design/deployment_profiles_plan.md sections 5.3 and 7.1).
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from compose._helpers import default_model_preload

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
    ('footprint', 'free_mib', 'profile'),
    [
        ('tiny', 3277, 'micro'),
        ('tiny', 24576, 'micro'),
        ('small', 8192, 'minimal'),
        ('small', 11263, 'minimal'),
        ('small', 11264, 'small'),
        # a 12 GB card with a display on it: 12,288 MiB total, 82 used
        ('small', 12206, 'small'),
        ('small', 24576, 'small'),
        ('standard', 24576, ''),
    ],
)
def test_gpu_profile_follows_the_table_of_plan_section_4(
    footprint: str, free_mib: int, profile: str
) -> None:
    result = _shell(f'footprint_gpu_profile {footprint} {free_mib}')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == profile


def test_the_card_thresholds_are_equal_in_bash_and_python() -> None:
    result = _shell('echo "$SMALL_MIN_FREE_MIB $MINIMAL_MIN_FREE_MIB"')
    assert result.stdout.split() == [str(fp.SMALL_MIN_FREE_MIB), str(fp.MINIMAL_MIN_FREE_MIB)]


def test_a_card_under_8_gb_is_refused_for_small_and_junk_is_refused() -> None:
    assert _shell('footprint_gpu_profile small 8191').returncode != 0
    assert _shell('footprint_gpu_profile huge 12288').returncode != 0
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
    default = default_model_preload()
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
    # compose default and the catalog move together to the measured cap.
    assert fp.value('standard', 'API_WORKERS_CAP') == '32'
    host = _bash(f'source "{SIZING_SH}"; api_workers_for_host', OP_NPROC='96')
    assert host.stdout.strip() == '32'


def test_compose_default_and_catalog_agree_on_api_workers() -> None:
    default = re.search(r'WEB_CONCURRENCY=\$\{API_WORKERS:-(\d+)\}', COMPOSE)
    rows = tomllib.loads((REPO_ROOT / 'src' / 'config' / 'env_catalog.toml').read_text())
    catalog = next(row['default'] for row in rows['setting'] if row['name'] == 'API_WORKERS')
    assert default
    assert default.group(1) == catalog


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
    assert [fp.value(f, 'OP_MODEL_ON_DEMAND') for f in fp.FOOTPRINTS] == ['true', 'true', 'false']


def test_floors_rise_with_the_footprint() -> None:
    for key in ('MIN_RAM_MIB', 'MIN_FREE_VRAM_MIB', 'AUTO_MIN_FREE_VRAM_MIB'):
        cells = [int(fp.value(f, key)) for f in fp.FOOTPRINTS]
        assert cells == sorted(cells), key


@pytest.mark.parametrize('listing', ['release-manifest.txt', 'Dockerfile'])
def test_footprint_sh_ships_wherever_host_sizing_sh_does(listing: str) -> None:
    text = (REPO_ROOT / listing).read_text()
    assert text.count('scripts/lib/footprint.sh') == text.count('scripts/lib/host_sizing.sh') > 0


# --- the layout (plan 07, section 5): packaging is its own setting, beside the footprint -------------------

HOME_SIZING_KEYS = (
    'OP_HOME_BULK_CONCURRENCY',
    'OP_HOME_FAST_CONCURRENCY',
    'OP_HOME_MAX_MEMORY_PER_CHILD_KB',
    'OP_HOME_APP_MEM_LIMIT',
    'OP_HOME_BACKUP_MEM_LIMIT',
)


@pytest.mark.parametrize('key', HOME_SIZING_KEYS)
def test_every_home_sizing_key_has_a_cell_for_every_footprint(key: str) -> None:
    """A `home` install on a `standard` host is otherwise sized as `tiny` (plan 07 section 5)."""
    assert all(fp.value(f, key) for f in fp.FOOTPRINTS), key


def test_the_home_cells_are_the_plan_values_and_the_backup_runner_keeps_its_two_gib_above_tiny() -> (
    None
):
    assert [fp.value(f, 'OP_HOME_APP_MEM_LIMIT') for f in fp.FOOTPRINTS] == [
        '4352m',
        '6400m',
        '12g',
    ]
    assert [fp.value(f, 'OP_HOME_BULK_CONCURRENCY') for f in fp.FOOTPRINTS] == ['1', '3', '4']
    assert [fp.value(f, 'OP_HOME_BACKUP_MEM_LIMIT') for f in fp.FOOTPRINTS] == ['768m', '2g', '2g']
    assert [fp.value(f, 'API_WORKERS_CAP_HOME') for f in fp.FOOTPRINTS] == ['1', '2', '8']
    assert fp.value('tiny', 'OP_PG_MAX_CONNECTIONS') == '64'


@pytest.mark.parametrize(
    'key',
    [
        'OP_STOP_GRACE_HOME',
        'OP_HOME_BULK_MEM_LIMIT',
        'OP_HOME_FAST_MEM_LIMIT',
        'OP_HOME_API_MEM_LIMIT',
    ],
)
def test_the_per_member_keys_of_the_split_home_workers_are_gone(key: str) -> None:
    assert key not in fp.TABLE
    assert f'{key})' not in FOOT_SH.read_text()


def test_the_layouts_and_the_valid_pairs_are_equal_in_bash_and_python() -> None:
    assert fp.LAYOUTS == ('home', 'scale')
    assert _shell('echo "${LAYOUTS[*]}"').stdout.split() == list(fp.LAYOUTS)
    for name in fp.FOOTPRINTS:
        assert _shell(f'layout_for_footprint {name}').stdout.strip() == fp.layout_for(name), name
    assert _shell('layout_valid home').returncode == 0
    assert _shell('layout_valid split').returncode != 0


def test_scale_needs_standard_and_home_works_with_all_three() -> None:
    def ok(layout: str, footprint: str) -> bool:
        return _shell(f'layout_pair_valid {layout} {footprint}').returncode == 0

    assert [ok('home', f) for f in fp.FOOTPRINTS] == [True, True, True]
    assert [ok('scale', f) for f in fp.FOOTPRINTS] == [False, False, True]
    assert not ok('split', 'standard')
    assert not ok('home', 'huge')


def test_a_v070_install_keeps_its_shape() -> None:
    """tiny and small become home, standard becomes scale (decision D2)."""
    assert [fp.layout_for(f) for f in fp.FOOTPRINTS] == ['home', 'home', 'scale']


def test_the_layout_is_read_from_the_environment_unknown_is_refused_and_unset_follows_the_footprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_LAYOUT', raising=False)
    monkeypatch.delenv('OP_FOOTPRINT', raising=False)
    assert fp.layout() == 'scale'
    monkeypatch.setenv('OP_FOOTPRINT', 'tiny')
    assert fp.layout() == 'home'
    monkeypatch.setenv('OP_FOOTPRINT', 'standard')
    monkeypatch.setenv('OP_LAYOUT', 'Home')
    assert fp.layout() == 'home'
    monkeypatch.setenv('OP_LAYOUT', 'split')
    with pytest.raises(EnvError, match='OP_LAYOUT'):
        fp.layout()


@pytest.mark.parametrize('footprint', fp.FOOTPRINTS)
@pytest.mark.parametrize('nproc', [2, 96])
def test_api_workers_on_home_use_the_home_cap_and_on_scale_the_scale_cap(
    footprint: str, nproc: int
) -> None:
    for lay, key in (('home', 'API_WORKERS_CAP_HOME'), ('scale', 'API_WORKERS_CAP')):
        if lay == 'scale' and footprint != 'standard':
            continue
        done = _bash(
            f'source "{SIZING_SH}"; api_workers_for_host',
            OP_NPROC=str(nproc),
            OP_FOOTPRINT=footprint,
            OP_LAYOUT=lay,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == str(min(nproc, int(fp.value(footprint, key)))), (
            lay,
            footprint,
        )
