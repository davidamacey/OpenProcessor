"""Defaults sized from the host: the API worker count (scripts/lib/host_sizing.sh).

The rule lives in exactly one place: API_WORKERS = min(nproc, 32). Both config generators (the
one-line installer and scripts/lib/config.sh) use it, and neither overwrites a value the user
already set.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SIZING_LIB = REPO_ROOT / 'scripts/lib/host_sizing.sh'
CONFIG_LIB = REPO_ROOT / 'scripts/lib/config.sh'
SETUP = REPO_ROOT / 'setup-openprocessor.sh'


def _bash(script: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', **env},
        timeout=60,
    )


@pytest.mark.parametrize(('cpus', 'workers'), [(1, '1'), (8, '8'), (32, '32'), (96, '32')])
def test_api_workers_are_the_cpu_count_capped_at_32(cpus: int, workers: str) -> None:
    result = _bash(f'source "{SIZING_LIB}"; api_workers_for_host', OP_NPROC=str(cpus))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == workers


def test_api_workers_fail_without_a_readable_cpu_count() -> None:
    result = _bash(f'source "{SIZING_LIB}"; nproc() {{ return 1; }}; api_workers_for_host')
    assert result.returncode != 0
    assert result.stdout.strip() == ''


def test_the_sizing_rule_lives_in_exactly_one_place() -> None:
    setup = SETUP.read_text()
    config = CONFIG_LIB.read_text()
    assert 'host_sizing_defaults' in setup
    assert 'api_workers_for_host' in config
    assert 'scripts/lib/host_sizing.sh' in setup
    assert 'host_sizing.sh' in config
    for text in (setup, config):
        assert 'MemTotal' not in text
    manifest = (REPO_ROOT / 'release-manifest.txt').read_text().split()
    assert 'scripts/lib/host_sizing.sh' in manifest


def test_gpu_profiles_carry_no_heap() -> None:
    for name in ('minimal', 'standard', 'full'):
        assert (
            'opensearch_heap'
            not in (REPO_ROOT / f'config_templates/profiles/{name}.json').read_text()
        )
    assert 'PROFILE_HEAP' not in (REPO_ROOT / 'scripts/lib/gpu.sh').read_text()
    assert 'PROFILE_HEAP' not in CONFIG_LIB.read_text()


def _project(tmp_path: Path) -> Path:
    proj = tmp_path / 'proj'
    shutil.copytree(REPO_ROOT / 'config_templates', proj / 'config_templates')
    shutil.copy(REPO_ROOT / 'env.template', proj / 'env.template')
    return proj


def _effective(proj: Path) -> str:
    """What Compose reads: the installer's computed values (.install/managed.env), then .env, which wins."""
    parts = [
        f.read_text() for f in (proj / '.install' / 'managed.env', proj / '.env') if f.is_file()
    ]
    return '\n'.join(parts)


def _generate(proj: Path, fn: str, **env: str) -> subprocess.CompletedProcess:
    return _bash(f'PROJECT_DIR="{proj}"; source "{CONFIG_LIB}"; {fn}', **env)


def test_config_sh_env_file_workers_come_from_the_host(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    result = _generate(proj, 'generate_env_file standard', OP_NPROC='12')
    assert result.returncode == 0, result.stderr
    assert re.search(r'^API_WORKERS=12$', _effective(proj), re.MULTILINE)


def test_config_sh_forced_regen_keeps_a_user_worker_count(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    (proj / '.env').write_text('GPU_PROFILE=standard\nAPI_WORKERS=5\n')
    result = _generate(proj, 'generate_env_file standard true', OP_NPROC='12')
    assert result.returncode == 0, result.stderr
    env = _effective(proj)
    assert re.search(r'^API_WORKERS=5$', env, re.MULTILINE)
    assert 'API_WORKERS=12' not in env


def test_env_template_names_no_heap() -> None:
    text = (REPO_ROOT / 'env.template').read_text()
    assert 'HEAP' not in text
    assert 'OP_SHARDS_PER_HEAP_GB' not in text


# --- PostgreSQL memory (scripts/lib/host_sizing.sh postgres_memory_for_host) ---------------------
# The container ceiling is a quarter of the host's memory between 2 and 64 GB; inside it the settings
# follow PostgreSQL's "Resource Consumption" and "Planner Cost Constants" guidance: shared_buffers a
# quarter, effective_cache_size three quarters, maintenance_work_mem a sixteenth up to 1 GB, work_mem
# 16 MB below a 16 GB ceiling and 32 MB from it.
@pytest.mark.parametrize(
    ('host_mb', 'expected'),
    [
        (
            8 * 1024,
            (
                'OP_PG_MEM_LIMIT=2048m OP_PG_SHARED_BUFFERS=512MB OP_PG_EFFECTIVE_CACHE_SIZE=1536MB '
                'OP_PG_MAINTENANCE_WORK_MEM=128MB OP_PG_WORK_MEM=16MB'
            ),
        ),
        (
            16 * 1024,
            (
                'OP_PG_MEM_LIMIT=4096m OP_PG_SHARED_BUFFERS=1024MB OP_PG_EFFECTIVE_CACHE_SIZE=3072MB '
                'OP_PG_MAINTENANCE_WORK_MEM=256MB OP_PG_WORK_MEM=16MB'
            ),
        ),
        (
            64 * 1024,
            (
                'OP_PG_MEM_LIMIT=16384m OP_PG_SHARED_BUFFERS=4096MB OP_PG_EFFECTIVE_CACHE_SIZE=12288MB '
                'OP_PG_MAINTENANCE_WORK_MEM=1024MB OP_PG_WORK_MEM=32MB'
            ),
        ),
        (
            503 * 1024,
            (
                'OP_PG_MEM_LIMIT=65536m OP_PG_SHARED_BUFFERS=16384MB OP_PG_EFFECTIVE_CACHE_SIZE=49152MB '
                'OP_PG_MAINTENANCE_WORK_MEM=1024MB OP_PG_WORK_MEM=32MB'
            ),
        ),
        (
            4 * 1024,
            (
                'OP_PG_MEM_LIMIT=2048m OP_PG_SHARED_BUFFERS=512MB OP_PG_EFFECTIVE_CACHE_SIZE=1536MB '
                'OP_PG_MAINTENANCE_WORK_MEM=128MB OP_PG_WORK_MEM=16MB'
            ),
        ),
    ],
)
def test_postgres_memory_scales_with_the_host(host_mb: int, expected: str) -> None:
    result = _bash(f'source "{SIZING_LIB}"; postgres_memory_for_host', OP_HOST_MEM_MB=str(host_mb))
    assert result.returncode == 0, result.stderr
    assert ' '.join(result.stdout.split()) == expected


def test_postgres_memory_fails_without_a_readable_host_memory() -> None:
    result = _bash(
        f'source "{SIZING_LIB}"; OP_MEMINFO=/nonexistent; postgres_memory_for_host',
    )
    assert result.returncode != 0
    assert result.stdout.strip() == ''


def test_the_installer_sizes_postgres_from_the_host_keeping_user_values() -> None:
    """``host_sizing_defaults`` sets every PostgreSQL memory key through ``env_set_default`` (which
    keeps a value the user chose)."""
    script = (
        f'source "{SIZING_LIB}"; log_error() {{ :; }}; '
        'env_set_default() { echo "$1=$2"; }; host_sizing_defaults'
    )
    result = _bash(script, OP_NPROC='8', OP_HOST_MEM_MB=str(16 * 1024))
    assert result.returncode == 0, result.stderr
    lines = result.stdout.split()
    assert 'API_WORKERS=8' in lines
    assert 'OP_PG_MEM_LIMIT=4096m' in lines
    assert 'OP_PG_SHARED_BUFFERS=1024MB' in lines
    assert 'OP_PG_WORK_MEM=16MB' in lines


def test_config_sh_writes_the_footprint_values_into_a_new_env(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    result = _generate(
        proj,
        'GPU_VRAM_MB=4096 GPU_VRAM_USED_MB=600; generate_env_file micro',
        OP_NPROC='12',
        OP_FOOTPRINT='tiny',
        FOOTPRINT_CHOICE='tiny',
    )
    assert result.returncode == 0, result.stderr
    env = _effective(proj)
    assert re.search(r'^OP_FOOTPRINT=tiny$', env, re.MULTILINE)
    assert re.search(r'^API_WORKERS=1$', env, re.MULTILINE)
    assert re.search(r'^OP_PG_SHARED_BUFFERS=256MB$', env, re.MULTILINE)
    assert re.search(
        r'^OP_MODEL_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder$', env, re.MULTILINE
    )


def test_config_sh_without_a_footprint_writes_none(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    result = _generate(proj, 'generate_env_file standard', OP_NPROC='12')
    assert result.returncode == 0, result.stderr
    assert not re.search(r'^OP_FOOTPRINT=', (proj / '.env').read_text(), re.MULTILINE)
