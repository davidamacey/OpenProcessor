"""`setup-openprocessor.sh --layout auto|home|scale`: the choice, the valid pairs, the upgrade of a v0.7.0 install.

Plan 07 (docs/design/v080_rust/07_deployment_layouts_plan.md) sections 5 and 6: a fresh install is `home` whatever
its footprint (decision D1); `scale` needs the `standard` footprint; an install made before layouts existed keeps its
shape (tiny and small are home, standard is scale) and is shown a hint (decision D2); on home `MEDIA_GPU_ID` follows
`API_GPU_ID` (one card for the app side); the PgBouncer overlay names services the home layout does not run.
Every external tool is a shim of tests/installer/shims; the installer starts nothing (`--no-start` or `--dry-run`).
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import compose_lines, configure, dry, env_file
from installer_harness import GPU_HOST

from src.config import footprint as fp


if TYPE_CHECKING:
    from installer_harness import Shimmed

# The harness pins OP_LAYOUT=scale like OP_FOOTPRINT=standard; these tests choose their own.
FRESH = {'OP_LAYOUT': '', 'OP_NPROC': '16'}
RAM_16G = '15900'
MOBILE = ('--encoder', 'mobileclip')


def _state(shimmed: Shimmed) -> dict[str, str]:
    return json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())


def _drop_layout(shimmed: Shimmed) -> None:
    """What a v0.7.0 install looks like: the layout was never written."""
    env = shimmed.root / 'inst' / '.env'
    env.write_text(
        ''.join(ln + '\n' for ln in env.read_text().splitlines() if not ln.startswith('OP_LAYOUT='))
    )


def test_a_fresh_install_is_home_whatever_its_footprint(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--footprint', 'standard', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_LAYOUT'] == 'home'
    assert _state(shimmed)['layout'] == 'home'
    assert 'LAYOUT home: 8 containers' in done.stdout
    # a home install on a standard host is sized as standard, not as tiny
    assert env['OP_HOME_APP_MEM_LIMIT'] == fp.value('standard', 'OP_HOME_APP_MEM_LIMIT')
    assert env['OP_HOME_BULK_CONCURRENCY'] == '4'
    assert env['API_WORKERS'] == fp.value('standard', 'API_WORKERS_CAP_HOME')


def test_an_explicit_auto_is_the_default(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--layout', 'auto', '--footprint', 'standard', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_LAYOUT'] == 'home'


def test_scale_is_the_split_layout_and_writes_no_home_cell(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--layout', 'scale', '--footprint', 'standard', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['OP_LAYOUT'] == 'scale'
    assert not [k for k in env if k.startswith('OP_HOME_') and env[k]]
    assert env['API_WORKERS'] == '16'
    assert 'LAYOUT scale: one container per queue' in done.stdout


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_scale_below_the_standard_footprint_is_refused_with_the_usage_code(
    shimmed: Shimmed, footprint: str
) -> None:
    done = dry(shimmed, '--layout', 'scale', '--footprint', footprint, tiers='core', **FRESH)
    assert done.returncode == 2, done.stdout + done.stderr
    assert 'scale needs the standard footprint' in done.stderr


def test_an_unknown_layout_is_a_usage_error(shimmed: Shimmed) -> None:
    done = dry(shimmed, '--layout', 'split', **FRESH)
    assert done.returncode == 2
    assert '--layout must be auto, home or scale' in done.stderr


def test_the_layout_in_the_environment_is_the_default_of_the_flag(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--footprint', 'standard', tiers='core', OP_LAYOUT='scale')
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_LAYOUT'] == 'scale'


def test_a_rerun_keeps_the_installed_layout(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--footprint', 'standard', tiers='core', **FRESH).returncode == 0
    done = configure(shimmed, tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_LAYOUT'] == 'home'
    assert 'keeping the installed layout: home' in done.stdout + done.stderr


def test_a_v070_standard_install_keeps_its_split_shape_and_is_shown_the_hint(
    shimmed: Shimmed,
) -> None:
    assert (
        configure(
            shimmed, '--layout', 'scale', '--footprint', 'standard', tiers='core', **FRESH
        ).returncode
        == 0
    )
    _drop_layout(shimmed)
    done = configure(shimmed, tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_LAYOUT'] == 'scale'
    assert './openprocessor layout set home' in done.stdout + done.stderr


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_a_v070_home_footprint_install_is_home_and_needs_no_hint(
    shimmed: Shimmed, footprint: str
) -> None:
    shimmed.gpus(f'0, NVIDIA Test Card, {4096 if footprint == "tiny" else 8192}, 500, 8.6\n')
    ram = RAM_16G
    assert (
        configure(
            shimmed, '--footprint', footprint, *MOBILE, tiers=None, OP_HOST_MEM_MB=ram, **FRESH
        ).returncode
        == 0
    )
    _drop_layout(shimmed)
    done = configure(shimmed, tiers=None, OP_HOST_MEM_MB=ram, OP_FOOTPRINT='', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_LAYOUT'] == 'home'
    assert 'layout set home' not in done.stdout + done.stderr


def test_changing_the_layout_rewrites_the_sizing_cells(shimmed: Shimmed) -> None:
    assert (
        configure(
            shimmed, '--layout', 'scale', '--footprint', 'standard', tiers='core', **FRESH
        ).returncode
        == 0
    )
    home = configure(shimmed, '--layout', 'home', tiers='core', **FRESH)
    assert home.returncode == 0, home.stdout + home.stderr
    env = env_file(shimmed)
    assert env['OP_LAYOUT'] == 'home'
    assert env['OP_HOME_APP_MEM_LIMIT'] == '12g'
    assert env['API_WORKERS'] == '8'
    back = configure(shimmed, '--layout', 'scale', tiers='core', **FRESH)
    assert back.returncode == 0, back.stdout + back.stderr
    env = env_file(shimmed)
    assert env['OP_LAYOUT'] == 'scale'
    assert not env.get('OP_HOME_APP_MEM_LIMIT')
    assert env['API_WORKERS'] == '16'


def test_on_home_the_media_card_follows_the_api_card(shimmed: Shimmed) -> None:
    """Compose renders one device id per list, so the combined container holds one card for the app side."""
    shimmed.gpus(GPU_HOST)
    done = configure(shimmed, '--footprint', 'standard', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert env['MEDIA_GPU_ID'] == env['API_GPU_ID']
    assert 'MEDIA_GPU_ID' in done.stdout + done.stderr


def test_on_scale_the_media_card_keeps_the_gpu_plans_own(shimmed: Shimmed) -> None:
    shimmed.gpus(GPU_HOST)
    done = configure(shimmed, '--layout', 'scale', '--footprint', 'standard', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    env = env_file(shimmed)
    assert 'MEDIA_GPU_ID' in env


@pytest.mark.parametrize(
    'extra',
    [
        {'OP_DB_POOLER': 'pgbouncer'},
        {'COMPOSE_FILE': 'docker-compose.yml:deploy/compose/docker-compose.pgbouncer.yml'},
    ],
)
def test_the_pgbouncer_overlay_is_refused_on_home(shimmed: Shimmed, extra: dict[str, str]) -> None:
    """The overlay names api-py and jobs-beat, which the home layout does not run."""
    done = dry(
        shimmed, '--layout', 'home', '--footprint', 'standard', tiers='core', **FRESH, **extra
    )
    assert done.returncode == 2, done.stdout + done.stderr
    assert 'PgBouncer' in done.stderr
    assert '--layout scale' in done.stderr


def test_the_pgbouncer_overlay_is_fine_on_scale(shimmed: Shimmed) -> None:
    done = dry(
        shimmed,
        '--layout',
        'scale',
        '--footprint',
        'standard',
        tiers='core',
        **FRESH,
        OP_DB_POOLER='pgbouncer',
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize('layout', ['home', 'scale'])
def test_the_dry_run_prints_the_plan_of_each_layout_and_starts_nothing(
    shimmed: Shimmed, layout: str
) -> None:
    done = dry(shimmed, '--layout', layout, '--footprint', 'standard', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    assert re.search(rf'^\s+LAYOUT {layout}:', done.stdout, re.M)
    assert shimmed.mutating_docker_calls() == []
    # the compose calls of a dry run are printed, never run
    assert all(' up -d' not in ln for ln in shimmed.log_lines('docker compose'))
    assert any('up -d' in ln for ln in compose_lines(shimmed, done))


def test_the_start_stops_what_the_layout_does_not_start_before_it_starts_the_new_set(
    shimmed: Shimmed,
) -> None:
    """A v0.7.0 home install still runs `api-py`, `jobs-beat` and the merged workers: `up --remove-orphans` alone
    leaves `api-py` and `jobs-beat` running beside the combined container."""
    assert (
        configure(
            shimmed, '--layout', 'scale', '--footprint', 'standard', tiers='core', **FRESH
        ).returncode
        == 0
    )
    shimmed.flag('services', 'api\npostgres\nframe-engine\n')
    shimmed.flag('services_layout_profiles', 'api-py\njobs-beat\njobs-worker\n')
    rows = ''.join(
        f'{"opinst-test"}|{shimmed.root / "inst"}|opinst-test-{s}-1||{s}\n'
        for s in ('api', 'api-py', 'jobs-beat', 'worker', 'worker-fast', 'flower')
    )
    (shimmed.state / 'containers.tsv').write_text(rows)
    done = dry(shimmed, '--layout', 'home', tiers='core', **FRESH)
    assert done.returncode == 0, done.stdout + done.stderr
    lines = compose_lines(shimmed, done)
    stop = next(i for i, ln in enumerate(lines) if ' stop api-py jobs-beat' in ln)
    rm = next(i for i, ln in enumerate(lines) if ' rm -f api-py jobs-beat' in ln)
    up = next(i for i, ln in enumerate(lines) if ' up -d --remove-orphans' in ln)
    assert stop < rm < up
    assert not any(' flower' in ln and ' stop ' in ln for ln in lines)


def test_a_smaller_footprint_on_a_scale_install_gives_way_to_home_but_an_explicit_scale_does_not(
    shimmed: Shimmed,
) -> None:
    """`footprint set small` re-runs the installer with only --footprint: the installed scale layout cannot hold it."""
    assert (
        configure(
            shimmed, '--layout', 'scale', '--footprint', 'standard', tiers='core', **FRESH
        ).returncode
        == 0
    )
    shimmed.gpus('0, NVIDIA Test Card, 8192, 500, 8.6\n')
    done = configure(
        shimmed, '--footprint', 'small', *MOBILE, tiers=None, OP_HOST_MEM_MB=RAM_16G, **FRESH
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_LAYOUT'] == 'home'
    assert 'footprint runs the home layout' in done.stdout + done.stderr
