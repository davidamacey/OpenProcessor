"""native_cargo_scoped.sh: the cargo hooks run on the crates a commit changes, with a fake cargo (plan 11 section 2.2)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]

# `cargo metadata` answers a two-crate graph (b depends on a); every other call is logged.
FAKE_NATIVE_CARGO = """#!/bin/bash
if [[ $2 == metadata ]]; then
    cat "$(dirname "$0")/metadata.json"
    exit 0
fi
echo "$*" >> "$FAKE_LOG"
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    (root / 'scripts/dev').mkdir(parents=True)
    (root / 'scripts/codegen').mkdir(parents=True)
    shutil.copy(REPO / 'scripts/dev/native_cargo_scoped.sh', root / 'scripts/dev/')
    shutil.copy(REPO / 'scripts/codegen/cargo_affected.py', root / 'scripts/codegen/')
    fake = root / 'scripts/dev/native_cargo.sh'
    fake.write_text(FAKE_NATIVE_CARGO)
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    packages = [
        {
            'name': 'a',
            'manifest_path': str(root / 'engine/crates/a/Cargo.toml'),
            'dependencies': [],
        },
        {
            'name': 'b',
            'manifest_path': str(root / 'engine/crates/b/Cargo.toml'),
            'dependencies': [{'name': 'a', 'kind': None}],
        },
    ]
    (root / 'scripts/dev/metadata.json').write_text(json.dumps({'packages': packages}))
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    return root


def run(root: Path, *args: str) -> tuple[int, str, str]:
    log = root / 'cargo.log'
    env = {**os.environ, 'FAKE_LOG': str(log)}
    env.pop('OP_CARGO_SCOPE', None)
    done = subprocess.run(
        ['bash', str(root / 'scripts/dev/native_cargo_scoped.sh'), *args],
        cwd=root, env=env, capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    return done.returncode, log.read_text() if log.exists() else '', done.stderr


def test_a_changed_crate_runs_with_its_dependents_only(tree: Path) -> None:
    rc, log, _ = run(tree, 'test', 'engine/crates/a/src/lib.rs')
    assert rc == 0
    assert log == 'cargo test -p a -p b --locked\n'


def test_clippy_gets_the_same_scope_with_its_flags(tree: Path) -> None:
    got = run(tree, 'clippy', 'engine/crates/b/src/lib.rs')[1]
    assert got == 'cargo clippy -p b --all-targets --locked -- -D warnings\n'


def test_doc_denies_rustdoc_warnings(tree: Path) -> None:
    got = run(tree, 'doc', 'engine/crates/b/src/lib.rs')[1]
    assert got == 'env RUSTDOCFLAGS=-D warnings cargo doc -p b --no-deps --locked\n'


def test_the_lock_file_runs_the_whole_workspace(tree: Path) -> None:
    assert (
        run(tree, 'test', 'engine/Cargo.lock', 'engine/crates/b/src/lib.rs')[1]
        == 'cargo test --workspace --locked\n'
    )


def test_the_forced_workspace(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_CARGO_SCOPE', 'workspace')
    log = tree / 'cargo.log'
    env = {**os.environ, 'FAKE_LOG': str(log)}
    subprocess.run(
        ['bash', str(tree / 'scripts/dev/native_cargo_scoped.sh'), 'test', 'engine/crates/b/x.rs'],
        cwd=tree, env=env, check=True, capture_output=True, timeout=60,
    )  # fmt: skip
    assert log.read_text() == 'cargo test --workspace --locked\n'


def test_no_rust_file_runs_nothing_and_succeeds(tree: Path) -> None:
    rc, log, _ = run(tree, 'test', 'engine/deny.toml')
    assert (rc, log) == (0, '')


def test_an_unknown_mode_is_refused(tree: Path) -> None:
    rc, log, err = run(tree, 'build', 'engine/crates/a/src/lib.rs')
    assert rc == 2
    assert log == ''
    assert 'usage' in err


def test_help_exits_zero() -> None:
    done = subprocess.run(
        ['bash', str(REPO / 'scripts/dev/native_cargo_scoped.sh'), '--help'],
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0
    assert 'OP_CARGO_SCOPE' in done.stdout
