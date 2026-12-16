"""A library-only install (no ``curation`` tier) is sized and loaded as a library.

Plan: docs/design/v080_rust/19_library_gpu_memory_plan.md, mechanism 1. With no curation tier the install
runs the photo-library stages only, so its GPU profile is ``library`` (lean batch, region, pool, lanes and
workers), its models load on demand and unload after 300 idle seconds, and only the active encoder's text
tower stays resident. Adding the ``curation`` tier on a later run moves it back to the project values: that
side clusters and labels with the whole model set and keeps it resident.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from _setup_dry_run_helpers import configure, env_file

from src.config import footprint as fp


if TYPE_CHECKING:
    from installer_harness import Shimmed


LIBRARY = 'core,cropwright,render'
PROJECT = 'core,curation,cropwright,render'
LIBRARY_SIZES = {
    'OP_FRAME_ENGINE_INPUT_MIB': '512',
    'OP_FRAME_ENGINE_POOL_MIB': '1536',
    'OP_FRAME_ENGINE_BUDGET_MIB': '1024',
    'OP_FRAME_ENGINE_LANES': '8',
    'OP_FRAME_ENGINE_WORKERS': '8',
}


def _install(shimmed: Shimmed, tiers: str, **env: str) -> dict[str, str]:
    done = configure(shimmed, tiers=tiers, **env)
    assert done.returncode == 0, done.stdout + done.stderr
    return env_file(shimmed)


def _install_keeping_tiers(shimmed: Shimmed, *extra: str) -> dict[str, str]:
    done = configure(shimmed, *extra, tiers=None)
    assert done.returncode == 0, done.stdout + done.stderr
    return env_file(shimmed)


def test_a_fresh_library_only_install_writes_the_library_profile_and_on_demand_residency(
    shimmed: Shimmed,
) -> None:
    env = _install(shimmed, LIBRARY)
    assert env['GPU_PROFILE'] == 'library'
    assert {key: env[key] for key in LIBRARY_SIZES} == LIBRARY_SIZES
    assert env['OP_MODEL_ON_DEMAND'] == 'true'
    assert env['OP_MODEL_IDLE_UNLOAD_S'] == '300'
    assert not env.get('OP_MODEL_PRELOAD'), (
        'the preload list is derived from the tiers at start, not written'
    )


def test_a_fresh_install_with_the_curation_tier_keeps_the_project_values(shimmed: Shimmed) -> None:
    env = _install(shimmed, PROJECT)
    assert env['GPU_PROFILE'] != 'library'
    assert env['OP_FRAME_ENGINE_INPUT_MIB'] != LIBRARY_SIZES['OP_FRAME_ENGINE_INPUT_MIB']
    assert env.get('OP_MODEL_ON_DEMAND', 'false') == 'false'
    assert env.get('OP_MODEL_IDLE_UNLOAD_S', '0') == '0'


def test_adding_the_curation_tier_moves_the_install_back_to_the_project_values(
    shimmed: Shimmed,
) -> None:
    assert _install(shimmed, LIBRARY)['GPU_PROFILE'] == 'library'
    env = _install(shimmed, PROJECT)
    assert env['GPU_PROFILE'] == 'standard'
    assert env['OP_FRAME_ENGINE_INPUT_MIB'] == '64'
    assert env['OP_FRAME_ENGINE_LANES'] == '1'
    assert env['OP_MODEL_ON_DEMAND'] == fp.value('standard', 'OP_MODEL_ON_DEMAND')
    assert env['OP_MODEL_IDLE_UNLOAD_S'] == fp.value('standard', 'OP_MODEL_IDLE_UNLOAD_S')


def test_dropping_the_curation_tier_gives_the_library_values_again(shimmed: Shimmed) -> None:
    assert _install(shimmed, PROJECT)['GPU_PROFILE'] == 'standard'
    env = _install(shimmed, LIBRARY)
    assert env['GPU_PROFILE'] == 'library'
    assert {key: env[key] for key in LIBRARY_SIZES} == LIBRARY_SIZES
    assert env['OP_MODEL_ON_DEMAND'] == 'true'


def test_a_rerun_of_a_library_install_changes_nothing(shimmed: Shimmed) -> None:
    first = _install(shimmed, LIBRARY)
    again = _install(shimmed, LIBRARY)
    for key in ('GPU_PROFILE', 'OP_MODEL_ON_DEMAND', 'OP_MODEL_IDLE_UNLOAD_S', *LIBRARY_SIZES):
        assert again[key] == first[key], key


def test_an_idle_time_the_user_set_survives_a_rerun(shimmed: Shimmed) -> None:
    _install(shimmed, LIBRARY)
    # a person's own value goes in .env, which wins over the one the installer computed
    path = shimmed.root / 'inst' / '.env'
    path.write_text(path.read_text() + 'OP_MODEL_IDLE_UNLOAD_S=600\n')
    assert _install(shimmed, LIBRARY)['OP_MODEL_IDLE_UNLOAD_S'] == '600'


def test_an_upgrade_without_profile_keeps_the_installed_profile_of_a_library_install(
    shimmed: Shimmed,
) -> None:
    """An install made before the ``library`` profile existed holds ``full`` with library tiers. A re-run
    that names no ``--profile`` and no tiers must not shrink its model set to ``library``: only a change
    of the tiers (the curation tier added or dropped) or ``--profile`` moves the profile."""
    _install(shimmed, LIBRARY)
    # the values the earlier install had computed live in managed.env
    path = shimmed.root / 'inst' / '.install' / 'managed.env'
    path.write_text(
        path.read_text()
        .replace('GPU_PROFILE=library', 'GPU_PROFILE=full')
        .replace('OP_FRAME_ENGINE_INPUT_MIB=512', 'OP_FRAME_ENGINE_INPUT_MIB=64')
    )
    env = env_file(shimmed)
    assert env['GPU_PROFILE'] == 'full'
    again = _install_keeping_tiers(shimmed)
    assert again['GPU_PROFILE'] == 'full'
    assert again['OP_FRAME_ENGINE_INPUT_MIB'] == '64'


def test_profile_flag_still_changes_the_profile_of_an_upgrade(shimmed: Shimmed) -> None:
    _install(shimmed, LIBRARY)
    assert _install_keeping_tiers(shimmed, '--profile', 'small')['GPU_PROFILE'] == 'small'
