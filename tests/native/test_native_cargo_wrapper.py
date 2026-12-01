"""``scripts/dev/native_cargo.sh`` runs cargo under the toolchain ``native/rust-toolchain.toml`` pins.

rustup picks the toolchain from the working directory, so a cargo started at the repository root
(what the hooks and CI did before) used the default toolchain, not the pinned one
(https://rust-lang.github.io/rustup/overrides.html). Run with ``pytest -m native tests/native``.
"""

from __future__ import annotations

import os
import re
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


def test_without_a_scratch_folder_the_build_goes_beside_the_git_common_dir() -> None:
    env = {
        k: v for k, v in os.environ.items() if k not in {'CARGO_TARGET_DIR', 'NATIVE_CARGO_SCRATCH'}
    }
    common = subprocess.run(  # fixed argument list, no shell
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    target = next(
        line for line in _run('env', env=env).splitlines() if line.startswith('CARGO_TARGET_DIR=')
    )
    assert target == f'CARGO_TARGET_DIR={Path(common).resolve() / "native-target" / ROOT.name}'
    assert ROOT not in Path(target.split('=', 1)[1]).parents


def test_hook_builds_keep_line_tables_only_unless_the_caller_chose() -> None:
    """Full debug info made each checkout's hook build folder about 8 GB (1 Dec 2026, a disk at 99 %)."""
    names = ('CARGO_PROFILE_DEV_DEBUG', 'CARGO_PROFILE_TEST_DEBUG')
    env = {k: v for k, v in os.environ.items() if k not in names}
    lines = set(_run('env', env=env).splitlines())
    assert {f'{name}=line-tables-only' for name in names} <= lines
    chosen = _run('env', env={**env, 'CARGO_PROFILE_DEV_DEBUG': 'full'}).splitlines()
    assert 'CARGO_PROFILE_DEV_DEBUG=full' in chosen
