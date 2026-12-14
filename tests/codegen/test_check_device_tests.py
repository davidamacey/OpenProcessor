"""The device-test guard catches each way a device test passes without running, and the tree is clean."""

from __future__ import annotations

import fcntl
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'codegen' / 'check_device_tests.py'


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


def test_the_self_test_proves_every_rule_catches_its_case():
    done = _run('--self-test')
    assert done.returncode == 0, done.stdout
    for rule in (
        'a direct env read',
        'a skip print',
        'a test that is not ignored',
        'a bare ignore',
        'a print-only test',
        'a writer without a judge',
        'a writer with an unknown tier',
    ):
        assert f'self-test {rule}: 1 violation(s), want 1: ok' in done.stdout


def test_the_self_test_accepts_a_judged_writer_a_child_test_and_an_asserting_helper():
    done = _run('--self-test')
    for case in (
        'a print-only test judged as a writer',
        'a printing child of another test',
        'a printing test that calls an asserting helper',
        'a print in a string or comment',
    ):
        assert f'self-test {case}: 0 violation(s), want 0: ok' in done.stdout


def test_the_engine_tree_has_no_device_test_that_passes_by_not_running():
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        done = _run()
    assert done.returncode == 0, done.stdout


def _run_with_planted(name: str, text: str) -> subprocess.CompletedProcess[str]:
    """Run the guard on the real tree with one planted test file; the exclusive lock keeps parallel workers (and the
    clean-tree test, which holds it shared) from seeing each other's files."""
    planted = ROOT / 'engine' / 'crates' / 'op_media' / 'tests' / name
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        planted.write_text(text, encoding='utf-8')
        try:
            return _run()
        finally:
            planted.unlink()


def test_a_server_crate_test_that_reads_an_input_directly_is_caught():
    done = _run_with_planted(
        'zz_planted_direct_read.rs',
        '#[test]\nfn a() { let _ = std::env::var("OP_MEDIA_LIST"); }\n',
    )
    assert done.returncode == 1, done.stdout
    assert 'zz_planted_direct_read.rs:2: reads the environment directly' in done.stdout


def test_a_test_that_prints_a_timing_and_asserts_nothing_is_caught():
    done = _run_with_planted(
        'zz_planted_print_only.rs', '#[test]\nfn timing() { println!("took {}", 1); }\n'
    )
    assert done.returncode == 1, done.stdout
    assert (
        'zz_planted_print_only.rs:2: a test that prints and asserts nothing (timing)' in done.stdout
    )
