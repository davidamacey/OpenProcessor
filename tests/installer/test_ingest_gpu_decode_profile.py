"""Every photo of an ingest goes through the frame engine, so no profile and no installer step has
an off switch for it: the profile files carry the engine's sizes and no ``ingest_gpu_decode`` key,
the installer writes the sizes and no ``OP_INGEST_GPU_DECODE``, and ``openprocessor gpu plan``
says what the engine takes on the primary card."""

from __future__ import annotations

import json
import re
import subprocess
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import REPO_ROOT
from test_cli_project import cli
from test_cli_vlm import set_env
from test_gpu_plan import gb, plan


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

PROFILES = REPO_ROOT / 'config_templates' / 'profiles'


def _cli_gpu_mib(name: str) -> int:
    text = (REPO_ROOT / 'scripts' / 'lib' / 'cli_gpu.sh').read_text()
    return int(re.search(rf'^{name}=(\d+)$', text, re.M).group(1))  # type: ignore[union-attr]


CONTEXT_MIB = _cli_gpu_mib('FRAME_ENGINE_CONTEXT_MIB')
#: Each engine size in the profile file and the .env key the installer writes it to.
ENGINE_KEYS = {
    'frame_engine_region_mib': 'OP_FRAME_ENGINE_REGION_MIB',
    'frame_engine_pool_mib': 'OP_FRAME_ENGINE_POOL_MIB',
    'frame_engine_budget_mib': 'OP_FRAME_ENGINE_BUDGET_MIB',
    'frame_engine_lanes': 'OP_FRAME_ENGINE_LANES',
    'frame_engine_workers': 'OP_FRAME_ENGINE_WORKERS',
}
#: The engine at its working sizes (region 1024 MiB, pool cap 4096 MiB, 16 lanes) and its context.
LANE_MIB = _cli_gpu_mib('FRAME_ENGINE_LANE_MIB')
ENGINE_LANES = 16
ENGINE_MIB = CONTEXT_MIB + 1024 + 4096 + ENGINE_LANES * LANE_MIB
PROFILE_NAMES = ('minimal', 'small', 'standard', 'full')
A6000 = '0, NVIDIA RTX A6000, 49140, 100, 8.6\n'
TI_12GB = '0, NVIDIA GeForce RTX 3080 Ti, 12288, 100, 8.6\n'


def _profile(name: str) -> dict:
    return json.loads((PROFILES / f'{name}.json').read_text())


def _shell(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, check=False, timeout=30
    )


@pytest.mark.parametrize('name', PROFILE_NAMES)
def test_a_profile_file_has_the_engine_sizes_and_no_decode_switch(name: str) -> None:
    profile = _profile(name)
    assert 'ingest_gpu_decode' not in profile
    assert set(ENGINE_KEYS) <= set(profile)


@pytest.mark.parametrize('name', PROFILE_NAMES)
def test_load_profile_exports_no_decode_flag(name: str) -> None:
    done = _shell(
        f'export PROJECT_DIR={REPO_ROOT}; source {REPO_ROOT}/scripts/lib/gpu.sh; '
        f'source {REPO_ROOT}/scripts/lib/colors.sh; load_profile {name}; '
        'echo "[${PROFILE_INGEST_GPU_DECODE-unset}]"'
    )
    assert done.stdout.strip() == '[unset]', done.stderr


def _generate_env(tmp_path: Path, name: str) -> str:
    shutil_root = tmp_path / 'proj'
    shutil_root.mkdir()
    (shutil_root / 'config_templates').symlink_to(REPO_ROOT / 'config_templates')
    (shutil_root / 'env.template').symlink_to(REPO_ROOT / 'env.template')
    done = _shell(
        f'export PROJECT_DIR={shutil_root}; source {REPO_ROOT}/scripts/lib/colors.sh; '
        f'source {REPO_ROOT}/scripts/lib/gpu.sh; source {REPO_ROOT}/scripts/lib/opensearch_heap.sh; '
        f'source {REPO_ROOT}/scripts/lib/config.sh; opensearch_heap_for_host() {{ echo 2g; }}; '
        f'generate_env_file {name} 0 true'
    )
    assert done.returncode == 0, done.stderr + done.stdout
    return (shutil_root / '.env').read_text()


@pytest.mark.parametrize('name', PROFILE_NAMES)
def test_setup_writes_the_engine_sizes_and_no_decode_flag(name: str, tmp_path: Path) -> None:
    text = _generate_env(tmp_path, name)
    assert 'OP_INGEST_GPU_DECODE' not in text
    p = _profile(name)
    for key, env in ENGINE_KEYS.items():
        assert f'\n{env}={p[key]}\n' in text


@pytest.mark.parametrize(
    ('gpus', 'profile'),
    [
        ([(0, gb(8), 0)], 'minimal'),
        ([(0, gb(20), 0)], 'standard'),
        ([(0, gb(48), 0), (1, gb(48), 0)], 'full'),
        ([(0, gb(24), 0), (1, gb(24), 0)], 'standard'),
        ([(0, gb(32), 0), (1, gb(32), 0)], 'standard'),
    ],
)
def test_installer_plan_matches_the_profile_file(
    gpus: list[tuple[int, int, int]], profile: str
) -> None:
    rc, kv, _ = plan(gpus)
    assert rc == 0
    assert kv['GPU_PROFILE'] == profile
    assert 'OP_INGEST_GPU_DECODE' not in kv
    for key, env in ENGINE_KEYS.items():
        assert kv[env] == str(_profile(profile)[key])


def test_gpu_plan_names_the_engine_and_has_no_decode_switch(shimmed: Shimmed, inst: Path) -> None:
    shimmed.gpus(A6000)
    set_env(inst, GPU_PROFILE='full', TRITON_GPU_ID='0')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    assert 'Frame engine (ingest): the frame engine holds about' in done.stdout
    assert 'GPU decode (ingest)' not in done.stdout + done.stderr
    assert 'need about' not in done.stdout + done.stderr


def test_gpu_plan_warns_but_does_not_refuse_a_card_without_room(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.gpus('0, NVIDIA RTX A6000, 24576, 100, 8.6\n')
    set_env(
        inst,
        GPU_PROFILE='standard',
        TRITON_GPU_ID='0',
        OP_FRAME_ENGINE_REGION_MIB='1024',
        OP_FRAME_ENGINE_POOL_MIB='4096',
        OP_FRAME_ENGINE_LANES=str(ENGINE_LANES),
    )
    done = cli(shimmed, inst, 'gpu', 'plan')
    need = f'need about {12288 + ENGINE_MIB} MiB'
    assert need not in done.stdout  # 24 GB holds the standard models and the engine
    shimmed.gpus(TI_12GB)
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert need in done.stdout + done.stderr
    assert 'ingest answers 503 engine_unavailable' in done.stdout + done.stderr


def test_gpu_plan_sizes_the_engine_from_its_settings(shimmed: Shimmed, inst: Path) -> None:
    shimmed.gpus(A6000)
    set_env(
        inst,
        GPU_PROFILE='full',
        TRITON_GPU_ID='0',
        OP_FRAME_ENGINE_REGION_MIB='1024',
        OP_FRAME_ENGINE_POOL_MIB='4096',
        OP_FRAME_ENGINE_LANES=str(ENGINE_LANES),
    )
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert f'the frame engine holds about {ENGINE_MIB} MiB on the primary card' in done.stdout
    set_env(inst, OP_FRAME_ENGINE_REGION_MIB='512', OP_FRAME_ENGINE_POOL_MIB='2048')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert f'about {ENGINE_MIB - 1024 - 4096 + 512 + 2048} MiB on the primary card' in done.stdout


def test_gpu_plan_counts_the_decode_lanes_buffers(shimmed: Shimmed, inst: Path) -> None:
    """A lane's nvJPEG buffers sit outside the pool cap, so the plan adds them per lane."""
    shimmed.gpus(A6000)
    set_env(
        inst,
        GPU_PROFILE='full',
        TRITON_GPU_ID='0',
        OP_FRAME_ENGINE_REGION_MIB='16',
        OP_FRAME_ENGINE_POOL_MIB='282',
        OP_FRAME_ENGINE_LANES='1',
    )
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert f'holds about {CONTEXT_MIB + 16 + 282 + LANE_MIB} MiB' in done.stdout
