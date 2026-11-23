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


def _generate(proj: Path, fn: str, **env: str) -> subprocess.CompletedProcess:
    return _bash(f'PROJECT_DIR="{proj}"; source "{CONFIG_LIB}"; {fn}', **env)


def test_config_sh_env_file_workers_come_from_the_host(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    result = _generate(proj, 'generate_env_file standard 0', OP_NPROC='12')
    assert result.returncode == 0, result.stderr
    assert re.search(r'^API_WORKERS=12$', (proj / '.env').read_text(), re.MULTILINE)


def test_config_sh_forced_regen_keeps_a_user_worker_count(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    (proj / '.env').write_text('GPU_PROFILE=standard\nAPI_WORKERS=5\n')
    result = _generate(proj, 'generate_env_file standard 0 true', OP_NPROC='12')
    assert result.returncode == 0, result.stderr
    env = (proj / '.env').read_text()
    assert re.search(r'^API_WORKERS=5$', env, re.MULTILINE)
    assert 'API_WORKERS=12' not in env


def test_env_template_names_no_heap() -> None:
    text = (REPO_ROOT / 'env.template').read_text()
    assert 'HEAP' not in text
    assert 'OP_SHARDS_PER_HEAP_GB' not in text
