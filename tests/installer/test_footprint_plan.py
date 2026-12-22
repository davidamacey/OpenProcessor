"""`--footprint tiny|small|standard|auto`: the plan, the refusals and what the install writes.

Plan section 7 of docs/design/deployment_profiles_plan.md. `recommend_plan` takes `footprint=` and
applies the footprint's free-VRAM floor and GPU profile; the installer resolves the footprint
(flag, else the installed one, else `auto` on a fresh install), refuses a host below its floors with
exit code 4 (`EXIT_GPU`), and writes the footprint's values into `.env`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import REPO_ROOT, SCRIPT

from src.clients import model_residency
from src.config import footprint as fp
from src.services.models import model_readiness


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LIBS = ' '.join(
    f'source "{REPO_ROOT / "scripts" / "lib" / name}";'
    for name in ('vlm_catalog.sh', 'model_groups.sh', 'footprint.sh')
)
# Under 10 GB free the library encoder PE-Core does not fit, and MobileCLIP2-S2 needs its licence accepted
# by the option (the installer never picks it silently).
MOBILE = ('--encoder', 'mobileclip')
RAM_16G = '15900'
RAM_64G = '65536'


def card(total_mib: int, used_mib: int = 0) -> str:
    return f'0, NVIDIA Test Card, {total_mib}, {used_mib}, 8.6\n'


def plan(total_mib: int, used_mib: int, *opts: str, tiers: str = '') -> tuple[int, dict[str, str]]:
    quoted = ' '.join(f"'{o}'" for o in opts)
    done = subprocess.run(
        [
            'bash',
            '-c',
            f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; {LIBS} recommend_plan "$1" "$2" {quoted}',
            '_',
            f'0 {total_mib} {used_mib}',
            tiers,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ},
    )
    kv = dict(ln.split('=', 1) for ln in done.stdout.splitlines() if not ln.startswith('warn='))
    return done.returncode, kv


# ---- recommend_plan ------------------------------------------------------------------------------


def test_a_4gb_card_is_refused_without_a_footprint_and_planned_with_tiny() -> None:
    rc, kv = plan(4096, 600)
    assert rc == 1
    assert '8 GB' in kv['refuse']
    rc, kv = plan(4096, 600, 'footprint=tiny')
    assert rc == 0, kv
    assert kv['GPU_PROFILE'] == 'micro'
    assert kv['FOOTPRINT'] == 'tiny'
    assert kv['tiers'] == 'core'


def test_tiny_is_refused_below_its_floor_and_names_the_footprint() -> None:
    rc, kv = plan(4096, 900, 'footprint=tiny')
    assert rc == 1
    assert 'tiny' in kv['refuse']
    assert '3.1 GiB' in kv['refuse'] or '3.2 GiB' in kv['refuse']
    rc, kv = plan(4096, 900, 'footprint=tiny', 'force=1')
    assert rc == 0, kv


@pytest.mark.parametrize(
    ('total_mib', 'used_mib', 'profile'),
    [(8192, 500, 'minimal'), (12288, 0, 'small'), (24576, 500, 'small'), (49152, 0, 'small')],
)
def test_small_caps_the_profile_by_the_card(total_mib: int, used_mib: int, profile: str) -> None:
    rc, kv = plan(total_mib, used_mib, 'footprint=small')
    assert rc == 0, kv
    assert kv['GPU_PROFILE'] == profile


def test_small_is_refused_on_a_6gb_card() -> None:
    rc, kv = plan(6144, 300, 'footprint=small')
    assert rc == 1
    assert 'small' in kv['refuse']


def test_a_big_card_does_not_raise_the_tiny_profile() -> None:
    rc, kv = plan(49152, 0, 'footprint=tiny')
    assert rc == 0, kv
    assert kv['GPU_PROFILE'] == 'micro'


def test_standard_and_no_footprint_plan_the_same() -> None:
    assert plan(24576, 0)[1].get('GPU_PROFILE') == 'standard'
    rc, kv = plan(24576, 0, 'footprint=standard')
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'standard'


def test_an_unknown_footprint_is_refused() -> None:
    rc, kv = plan(24576, 0, 'footprint=huge')
    assert rc == 1
    assert 'huge' in kv['refuse']


def test_the_micro_floor_is_the_tiny_floor_of_the_table_in_whole_gb() -> None:
    done = subprocess.run(
        ['bash', '-c', f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; _engine_need_gb micro'],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert int(done.stdout) == round(int(fp.value('tiny', 'MIN_FREE_VRAM_MIB')) / 1024)


# ---- the installer -------------------------------------------------------------------------------


def _state(shimmed: Shimmed) -> dict[str, str]:
    return json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())


def test_tiny_on_a_4gb_card_installs_the_home_values(shimmed: Shimmed) -> None:
    shimmed.gpus(card(4096, 600))
    done = configure(
        shimmed, '--footprint', 'tiny', *MOBILE, tiers=None, OP_HOST_MEM_MB=RAM_16G, OP_NPROC='8'
    )
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_FOOTPRINT'] == 'tiny'
    assert env['GPU_PROFILE'] == 'micro'
    assert env['API_WORKERS'] == '1'
    assert env['OP_PG_SHARED_BUFFERS'] == fp.value('tiny', 'OP_PG_SHARED_BUFFERS')
    assert env['OP_MODEL_IDLE_UNLOAD_S'] == '300'
    assert env['OP_STAGED_INGEST'] == 'true'
    assert env['OP_MODEL_PRELOAD'] == 'mobileclip2_s2_text_encoder'
    assert env['OP_TIERS'] == 'core,cropwright'
    assert _state(shimmed)['footprint'] == 'tiny'
    assert '  FOOT tiny' in done.stdout


def test_the_tiers_the_user_names_win_over_the_footprint_default(shimmed: Shimmed) -> None:
    shimmed.gpus(card(4096, 600))
    done = configure(shimmed, '--footprint', 'tiny', *MOBILE, tiers='core', OP_HOST_MEM_MB=RAM_16G)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_TIERS'] == 'core'


@pytest.mark.parametrize(
    ('gpu', 'ram', 'chosen'),
    [
        (card(4096, 600), '9000', 'tiny'),
        (card(8192, 500), RAM_16G, 'small'),
        (card(49152, 0), RAM_64G, 'standard'),
    ],
)
def test_auto_is_the_default_on_a_fresh_install(
    shimmed: Shimmed, gpu: str, ram: str, chosen: str
) -> None:
    shimmed.gpus(gpu)
    done = configure(shimmed, *MOBILE, tiers='core', OP_HOST_MEM_MB=ram, OP_FOOTPRINT='')
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_FOOTPRINT'] == chosen
    assert f'  FOOT {chosen}' in done.stdout


def test_an_explicit_auto_picks_like_no_option(shimmed: Shimmed) -> None:
    shimmed.gpus(card(8192, 500))
    done = configure(shimmed, '--footprint', 'auto', *MOBILE, tiers='core', OP_HOST_MEM_MB=RAM_16G)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_FOOTPRINT'] == 'small'


def test_a_host_below_every_floor_is_refused_with_exit_4(shimmed: Shimmed) -> None:
    shimmed.gpus(card(4096, 600))
    done = dry(shimmed, tiers='core', OP_HOST_MEM_MB='4000', OP_FOOTPRINT='')
    assert done.returncode == 4
    assert 'footprint' in done.stderr
    assert 'RAM' in done.stderr


def test_an_explicit_footprint_the_host_cannot_hold_is_refused_with_exit_4(
    shimmed: Shimmed,
) -> None:
    shimmed.gpus(card(8192, 500))
    done = dry(shimmed, '--footprint', 'standard', tiers='core', OP_HOST_MEM_MB=RAM_16G)
    assert done.returncode == 4
    assert 'standard' in done.stderr
    assert 'RAM' in done.stderr


def test_force_installs_below_the_floors(shimmed: Shimmed) -> None:
    shimmed.gpus(card(8192, 500))
    done = dry(shimmed, '--footprint', 'standard', '--force', tiers='core', OP_HOST_MEM_MB=RAM_16G)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_refusal_under_wsl_prints_the_wslconfig_lines(shimmed: Shimmed, tmp_path: Path) -> None:
    version = tmp_path / 'proc_version'
    version.write_text('Linux version 5.15.153.1-microsoft-standard-WSL2\n')
    shimmed.gpus(card(8192, 500))
    done = dry(
        shimmed,
        '--footprint',
        'small',
        tiers='core',
        OP_HOST_MEM_MB='8000',
        OP_PROC_VERSION=str(version),
    )
    assert done.returncode == 4
    assert '.wslconfig' in done.stderr
    assert 'memory=' in done.stderr


@pytest.mark.parametrize('value', ['huge', 'Tiny ', 'scale'])
def test_a_bad_footprint_is_a_usage_error(shimmed: Shimmed, value: str) -> None:
    done = dry(shimmed, '--footprint', value, tiers='core')
    assert done.returncode == 2
    assert '--footprint' in done.stderr


def test_a_home_footprint_refuses_the_arbiter_containers(shimmed: Shimmed) -> None:
    shimmed.gpus(card(8192, 500))
    assert (
        configure(
            shimmed, '--footprint', 'small', *MOBILE, tiers='core', OP_HOST_MEM_MB=RAM_16G
        ).returncode
        == 0
    )
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(env_path.read_text() + 'OP_GPU_ARBITER_CONTAINERS=vlm\n')
    done = dry(shimmed, tiers='core', OP_HOST_MEM_MB=RAM_16G, OP_FOOTPRINT='')
    assert done.returncode == 4
    assert 'OP_GPU_ARBITER_CONTAINERS' in done.stderr


def test_a_rerun_keeps_the_installed_footprint_and_the_values_the_user_set(
    shimmed: Shimmed,
) -> None:
    shimmed.gpus(card(8192, 500))
    assert (
        configure(
            shimmed, '--footprint', 'small', *MOBILE, tiers='core', OP_HOST_MEM_MB=RAM_16G
        ).returncode
        == 0
    )
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(env_path.read_text() + 'OP_PG_WORK_MEM=12MB\n')
    shimmed.gpus(card(49152, 0))
    done = configure(shimmed, tiers='core', OP_HOST_MEM_MB=RAM_64G, OP_FOOTPRINT='')
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_FOOTPRINT'] == 'small'
    assert env['OP_PG_WORK_MEM'] == '12MB'
    assert _state(shimmed)['footprint'] == 'small'


@pytest.mark.parametrize('tiers', ['core,curation,cropwright', 'core,cropwright'])
def test_a_rerun_on_a_12gb_card_with_a_display_is_not_refused(shimmed: Shimmed, tiers: str) -> None:
    """The install was planned with more of the card in use; at 12,206 MiB free the card is in the small
    class, and the re-run keeps its tiers and PE encoder."""
    shimmed.gpus(card(12288, 1025))
    first = configure(shimmed, tiers=tiers, OP_HOST_MEM_MB=RAM_64G)
    assert first.returncode == 0, first.stdout + first.stderr
    shimmed.gpus(card(12288, 82))
    done = configure(shimmed, tiers=None, OP_HOST_MEM_MB=RAM_64G, OP_FOOTPRINT='')
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_TIERS'] == tiers
    assert env['OP_CORE_ENCODER'] == 'pe'


def test_a_different_footprint_rewrites_the_values_of_the_old_one(shimmed: Shimmed) -> None:
    shimmed.gpus(card(12288, 2000))
    assert (
        configure(shimmed, '--footprint', 'small', tiers='core', OP_HOST_MEM_MB=RAM_64G).returncode
        == 0
    )
    assert env_file(shimmed)['OP_MODEL_IDLE_UNLOAD_S'] == '300'
    assert env_file(shimmed)['OP_MODEL_PRELOAD'] == 'pe_text_encoder'
    shimmed.gpus(card(49152, 0))
    done = configure(
        shimmed, '--footprint', 'standard', tiers='core,curation', OP_HOST_MEM_MB=RAM_64G
    )
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_FOOTPRINT'] == 'standard'
    assert env['OP_MODEL_IDLE_UNLOAD_S'] == '0'
    assert env['OP_STAGED_INGEST'] == 'false'
    assert env['OP_MODEL_PRELOAD'] == ''
    assert env['OP_PG_MEM_LIMIT'] != fp.value('small', 'OP_PG_MEM_LIMIT')
    assert env['GPU_PROFILE'] in {'standard', 'full'}


def test_a_12gb_card_on_standard_with_curation_loads_its_models_on_first_use(
    shimmed: Shimmed, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card cannot keep the whole model set, so nothing may switch loading on first use off: not the
    footprint's cells, and not a line an earlier install wrote."""
    shimmed.gpus(card(12288, 600))
    options = ('--footprint', 'standard')
    assert (
        configure(shimmed, *options, tiers='core,curation', OP_HOST_MEM_MB=RAM_64G).returncode == 0
    )
    managed = shimmed.root / 'inst' / '.install' / 'managed.env'
    managed.write_text(managed.read_text() + 'OP_MODEL_ON_DEMAND=false\n')
    done = configure(shimmed, *options, tiers='core,curation', OP_HOST_MEM_MB=RAM_64G)
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_FOOTPRINT'] == 'standard'
    assert env['OP_TIERS'].split(',').count('curation') == 1
    assert 'OP_MODEL_ON_DEMAND' not in env

    monkeypatch.setenv('OP_MODEL_PRELOAD', env.get('OP_MODEL_PRELOAD', ''))
    assert 'pe_crop_encoder' not in model_residency.preloaded_models()
    assert model_residency.loads_on_demand('pe_crop_encoder')
    assert model_readiness.on_demand_model_names([], ['pe_crop_encoder']) == ['pe_crop_encoder']


def test_an_install_made_before_footprints_stays_standard(shimmed: Shimmed) -> None:
    shimmed.gpus(card(49152, 0))
    assert (
        configure(shimmed, tiers='core', OP_HOST_MEM_MB=RAM_64G, OP_FOOTPRINT='standard').returncode
        == 0
    )
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(
        '\n'.join(
            ln for ln in env_path.read_text().splitlines() if not ln.startswith('OP_FOOTPRINT=')
        )
        + '\n'
    )
    shimmed.gpus(card(12288, 0))
    done = configure(shimmed, tiers='core', OP_HOST_MEM_MB=RAM_16G, OP_FOOTPRINT='')
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_FOOTPRINT'] == 'standard'


def test_gpu_plan_knows_the_micro_profile_the_way_the_installer_does() -> None:
    table = (REPO_ROOT / 'scripts' / 'lib' / 'cli_gpu.sh').read_text()
    row = re.search(r'micro\) primary_mib=(\d+)', table)
    assert row
    done = subprocess.run(
        ['bash', '-c', f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; _engine_need_gb micro'],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert int(row.group(1)) == int(done.stdout) * 1024


@pytest.mark.parametrize(
    ('footprint', 'total_mib', 'used_mib', 'profile'),
    [
        ('standard', 49152, 3072, 'standard'),
        ('standard', 24576, 0, 'standard'),
        ('standard', 12288, 0, 'small'),
        ('standard', 8192, 0, 'minimal'),
        ('small', 49152, 3072, 'small'),
        ('tiny', 49152, 3072, 'micro'),
    ],
)
def test_a_footprint_without_a_cap_keeps_the_card_profile(
    footprint: str, total_mib: int, used_mib: int, profile: str
) -> None:
    rc, kv = plan(total_mib, used_mib, f'footprint={footprint}')
    assert rc == 0, kv
    assert kv['GPU_PROFILE'] == profile


def test_an_engine_gpu_plan_sizes_the_profile_from_the_engine_card(shimmed: Shimmed) -> None:
    """--layout home --gpu-plan engine=0 on a host whose smallest usable card is a 12 GB one: the profile
    follows GPU 0 (46 GB free, full), not the card the automatic placement had chosen for the engine."""
    shimmed.gpus(
        '0, NVIDIA RTX A6000, 49140, 3000, 8.6\n'
        '1, NVIDIA GeForce RTX 3080 Ti, 12288, 100, 8.6\n'
        '2, NVIDIA RTX A6000, 49140, 100, 8.6\n'
    )
    done = configure(
        shimmed,
        '--layout',
        'home',
        '--gpu-plan',
        'engine=0',
        tiers='core,curation,cropwright',
        OP_HOST_MEM_MB=RAM_64G,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_FOOTPRINT'] == 'standard'
    assert env['GPU_PROFILE'] == 'full'
    assert env['OP_FRAME_ENGINE_LANES'] != '1'


def test_a_footprint_cap_below_the_library_profile_still_wins() -> None:
    """An install without the curation tier gets `library` in place of `standard` or `full`, never in place of
    the smaller profile a footprint caps the card at."""
    rc, kv = plan(49152, 0, 'footprint=small', tiers='core cropwright render')
    assert rc == 0, kv
    assert kv['GPU_PROFILE'] == 'small'
    rc, kv = plan(49152, 0, 'footprint=standard', tiers='core cropwright render')
    assert rc == 0, kv
    assert kv['GPU_PROFILE'] == 'library'
