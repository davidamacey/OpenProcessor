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

# `cargo metadata` answers a two-crate graph (b, a binary, depends on the library a); every other call
# is logged, and fails when its command line holds $FAKE_FAIL.
FAKE_NATIVE_CARGO = """#!/bin/bash
if [[ $2 == metadata ]]; then
    cat "$(dirname "$0")/metadata.json"
    exit 0
fi
echo "$*" >> "$FAKE_LOG"
if [[ -n ${FAKE_FAIL:-} && $* == *"$FAKE_FAIL"* ]]; then
    exit 101
fi
"""


NEXTEST = 'env NEXTEST_TEST_THREADS=16 cargo nextest run'
WHOLE_WORKSPACE_TEST = (
    f'{NEXTEST} --workspace --locked --no-tests=pass\ncargo test --doc --workspace --locked\n'
)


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
            'targets': [{'kind': ['lib']}, {'kind': ['test']}],
        },
        {
            'name': 'b',
            'manifest_path': str(root / 'engine/crates/b/Cargo.toml'),
            'dependencies': [{'name': 'a', 'kind': None}],
            'targets': [{'kind': ['bin']}],
        },
    ]
    (root / 'scripts/dev/metadata.json').write_text(json.dumps({'packages': packages}))
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    return root


def run(root: Path, *args: str, **extra: str) -> tuple[int, str, str]:
    log = root / 'cargo.log'
    env = {**os.environ, 'FAKE_LOG': str(log)}
    for name in ('OP_CARGO_SCOPE', 'NEXTEST_TEST_THREADS', 'FAKE_FAIL'):
        env.pop(name, None)
    env |= extra
    done = subprocess.run(
        ['bash', str(root / 'scripts/dev/native_cargo_scoped.sh'), *args],
        cwd=root, env=env, capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    return done.returncode, log.read_text() if log.exists() else '', done.stderr


def test_a_changed_crate_runs_with_its_dependents_only(tree: Path) -> None:
    rc, log, _ = run(tree, 'test', 'engine/crates/a/src/lib.rs')
    assert rc == 0
    assert log == f'{NEXTEST} -p a -p b --locked --no-tests=pass\ncargo test --doc -p a --locked\n'


def test_a_scope_of_binaries_alone_has_no_doc_test_run(tree: Path) -> None:
    # `cargo test --doc` refuses a selection without a library target
    rc, log, _ = run(tree, 'test', 'engine/crates/b/src/main.rs')
    assert rc == 0
    assert log == f'{NEXTEST} -p b --locked --no-tests=pass\n'


def test_the_callers_thread_count_is_kept(tree: Path) -> None:
    log = run(tree, 'test', 'engine/crates/b/src/main.rs', NEXTEST_TEST_THREADS='4')[1]
    assert log.startswith('env NEXTEST_TEST_THREADS=4 cargo nextest run -p b ')


def test_a_failing_test_stops_before_the_doc_tests(tree: Path) -> None:
    rc, log, _ = run(tree, 'test', 'engine/crates/a/src/lib.rs', FAKE_FAIL='nextest')
    assert rc == 101
    assert '--doc' not in log


def test_a_failing_doc_test_fails_the_hook(tree: Path) -> None:
    rc, log, _ = run(tree, 'test', 'engine/crates/a/src/lib.rs', FAKE_FAIL='--doc')
    assert rc == 101
    assert '--doc' in log


def test_clippy_gets_the_same_scope_with_its_flags(tree: Path) -> None:
    got = run(tree, 'clippy', 'engine/crates/b/src/lib.rs')[1]
    assert got == 'cargo clippy -p b --all-targets --locked -- -D warnings\n'


def test_doc_denies_rustdoc_warnings(tree: Path) -> None:
    got = run(tree, 'doc', 'engine/crates/b/src/lib.rs')[1]
    assert got == 'env RUSTDOCFLAGS=-D warnings cargo doc -p b --no-deps --locked\n'


def test_the_lock_file_runs_the_whole_workspace(tree: Path) -> None:
    got = run(tree, 'test', 'engine/Cargo.lock', 'engine/crates/b/src/lib.rs')[1]
    assert got == WHOLE_WORKSPACE_TEST


def test_the_forced_workspace(tree: Path) -> None:
    rc, log, _ = run(tree, 'test', 'engine/crates/b/x.rs', OP_CARGO_SCOPE='workspace')
    assert (rc, log) == (0, WHOLE_WORKSPACE_TEST)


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
