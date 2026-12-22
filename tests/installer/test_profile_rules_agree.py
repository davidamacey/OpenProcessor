"""The three places that hold the hardware-profile numbers must agree.

The one-line installer (`setup-openprocessor.sh`), the checkout setup (`scripts/lib/gpu.sh`), the
`openprocessor gpu plan` table (`scripts/lib/cli_gpu.sh`) and the profile files each carry a copy
of the rule; the installer cannot source the others, so this test keeps them equal.
"""

from __future__ import annotations

import json
import re
import stat
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT, SCRIPT, run_bash


if TYPE_CHECKING:
    from pathlib import Path

GPU_SH = REPO_ROOT / 'scripts' / 'lib' / 'gpu.sh'
CLI_GPU_SH = REPO_ROOT / 'scripts' / 'lib' / 'cli_gpu.sh'
PROFILES = ('minimal', 'small', 'standard', 'library', 'full')
CARD_GB = (8, 10, 12, 16, 24, 32, 48)

# What nvidia-smi answers for one card: total MiB, used MiB.
FAKE_SMI = """#!/bin/bash
case "$*" in
    *count*) echo 1 ;;
    *memory.total*) echo "$FAKE_TOTAL_MIB" ;;
    *memory.used*) echo "$FAKE_USED_MIB" ;;
    *compute_cap*) echo 8.6 ;;
    *name*) echo "Fake Card" ;;
esac
"""


def _profile_json(name: str) -> dict:
    return json.loads((REPO_ROOT / 'config_templates' / 'profiles' / f'{name}.json').read_text())


def _installer(expr: str) -> str:
    footprint = REPO_ROOT / 'scripts' / 'lib' / 'footprint.sh'
    done = run_bash(f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; source "{footprint}"; {expr}')
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _checkout_profile(tmp_path: Path, total_mib: int, used_mib: int) -> str:
    smi = tmp_path / 'nvidia-smi'
    smi.write_text(FAKE_SMI)
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    done = run_bash(
        f'PATH="{tmp_path}:$PATH" FAKE_TOTAL_MIB={total_mib} FAKE_USED_MIB={used_mib} '
        f'bash -c \'source "{GPU_SH}"; select_profile; echo "$SELECTED_PROFILE"\''
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize('card_gb', CARD_GB)
def test_the_checkout_setup_and_the_installer_pick_the_same_profile(
    tmp_path: Path, card_gb: int
) -> None:
    assert _checkout_profile(tmp_path, card_gb * 1024, 0) == _installer(
        f'_profile_for_free_mib {card_gb * 1024}'
    )


def test_the_checkout_setup_counts_free_memory_not_total(tmp_path: Path) -> None:
    used_mib = 1024 + 512
    assert _checkout_profile(tmp_path, 12 * 1024, used_mib) == _installer(
        f'_profile_for_free_mib {12 * 1024 - used_mib}'
    )


@pytest.mark.parametrize('free_mib', [8192, 11263, 11264, 12206, 16383, 16384, 40959, 40960])
def test_the_checkout_setup_and_the_installer_agree_at_each_threshold(
    tmp_path: Path, free_mib: int
) -> None:
    assert _checkout_profile(tmp_path, free_mib, 0) == _installer(
        f'_profile_for_free_mib {free_mib}'
    )


@pytest.mark.parametrize('profile', PROFILES)
def test_engine_need_equals_the_gpu_plan_primary_model_table(profile: str) -> None:
    arms = re.findall(r'(\w+|\*)\) primary_mib=(\d+)', CLI_GPU_SH.read_text())
    # the `*)` arm is standard
    table = {('standard' if arm == '*' else arm): mib for arm, mib in arms}
    assert int(_installer(f'_engine_need_gb {profile}')) * 1024 == int(table[profile])


@pytest.mark.parametrize('profile', PROFILES)
def test_frame_engine_sizes_equal_the_profile_file(profile: str) -> None:
    data = _profile_json(profile)
    want = ' '.join(
        str(data[k])
        for k in (
            'frame_engine_input_mib',
            'frame_engine_pool_mib',
            'frame_engine_budget_mib',
            'frame_engine_lanes',
            'frame_engine_workers',
        )
    )
    assert _installer(f'_frame_engine_sizes_for_profile {profile}') == want
