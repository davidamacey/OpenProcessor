"""``scripts/dev/native_cargo.sh`` runs cargo under the toolchain ``native/rust-toolchain.toml`` pins.

rustup picks the toolchain from the working directory, so a cargo started at the repository root
(what the hooks and CI did before) used the default toolchain, not the pinned one
(https://rust-lang.github.io/rustup/overrides.html). Run with ``pytest -m native tests/native``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.native

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / 'scripts' / 'dev' / 'native_cargo.sh'


def _pinned_channel() -> str:
    text = (ROOT / 'native' / 'rust-toolchain.toml').read_text(encoding='utf-8')
    match = re.search(r'^channel = "([\d.]+)"', text, re.MULTILINE)
    assert match
    return match.group(1)


def _run(*argv: str, env: dict[str, str] | None = None) -> str:
    done = subprocess.run(  # fixed argument list, no shell
        [str(WRAPPER), *argv],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_wrapper_resolves_the_pinned_toolchain_from_the_repository_root() -> None:
    assert _run('rustc', '--version').startswith(f'rustc {_pinned_channel()} ')


def test_the_build_goes_to_the_scratch_folder_not_into_the_checkout(tmp_path: Path) -> None:
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    env = {k: v for k, v in os.environ.items() if k != 'CARGO_TARGET_DIR'}
    env['NATIVE_CARGO_SCRATCH'] = str(scratch)
    assert _run('env', env=env).count(f'CARGO_TARGET_DIR={scratch / ROOT.name}') == 1


def _checkout(tmp_path: Path) -> Path:
    """A fresh git repository holding a copy of the wrapper, so the developer's git config cannot leak in."""
    repo = tmp_path / 'checkout-x'
    (repo / 'scripts' / 'dev').mkdir(parents=True)
    (repo / 'native').mkdir()
    shutil.copy(WRAPPER, repo / 'scripts' / 'dev' / WRAPPER.name)
    subprocess.run(
        ['git', 'init', '-q', str(repo)], check=True, env=_clean_env()
    )  # fixed argument list
    return repo


def _clean_env() -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items() if k not in {'CARGO_TARGET_DIR', 'NATIVE_CARGO_SCRATCH'}
    }
    env.update({'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1'})
    return {k: v for k, v in env.items() if not k.startswith('GIT_') or k.startswith('GIT_CONFIG')}


def _target_lines(repo: Path, env: dict[str, str]) -> list[str]:
    done = subprocess.run(  # fixed argument list, no shell
        [str(repo / 'scripts' / 'dev' / WRAPPER.name), 'env'],
        cwd=repo, capture_output=True, text=True, timeout=60, check=True, env=env,
    )  # fmt: skip
    return [line for line in done.stdout.splitlines() if line.startswith('CARGO_TARGET_DIR=')]


def test_the_git_setting_names_the_parent_of_the_build_folder(tmp_path: Path) -> None:
    repo = _checkout(tmp_path)
    parent = tmp_path / 'cargo-parent'
    subprocess.run(  # fixed argument list, no shell
        ['git', '-C', str(repo), 'config', 'op.cargoScratch', str(parent)],
        check=True,
        env=_clean_env(),
    )
    assert _target_lines(repo, _clean_env()) == [f'CARGO_TARGET_DIR={parent / repo.name}']


def test_with_nothing_set_cargo_keeps_its_default_and_nothing_lands_in_git(tmp_path: Path) -> None:
    repo = _checkout(tmp_path)
    assert _target_lines(repo, _clean_env()) == []
    assert not (repo / '.git' / 'native-target').exists()


def test_the_environment_scratch_wins_over_the_git_setting(tmp_path: Path) -> None:
    repo = _checkout(tmp_path)
    subprocess.run(  # fixed argument list, no shell
        ['git', '-C', str(repo), 'config', 'op.cargoScratch', str(tmp_path / 'from-git')],
        check=True, env=_clean_env(),
    )  # fmt: skip
    env = {**_clean_env(), 'NATIVE_CARGO_SCRATCH': str(tmp_path / 'from-env')}
    assert _target_lines(repo, env) == [f'CARGO_TARGET_DIR={tmp_path / "from-env" / repo.name}']


def test_hook_builds_keep_line_tables_only_unless_the_caller_chose() -> None:
    """Full debug info made each checkout's hook build folder about 8 GB (1 Dec 2026, a disk at 99 %)."""
    names = ('CARGO_PROFILE_DEV_DEBUG', 'CARGO_PROFILE_TEST_DEBUG')
    env = {k: v for k, v in os.environ.items() if k not in names}
    lines = set(_run('env', env=env).splitlines())
    assert {f'{name}=line-tables-only' for name in names} <= lines
    chosen = _run('env', env={**env, 'CARGO_PROFILE_DEV_DEBUG': 'full'}).splitlines()
    assert 'CARGO_PROFILE_DEV_DEBUG=full' in chosen
