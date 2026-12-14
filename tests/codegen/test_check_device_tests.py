"""The device-test guard catches each way a device test passes without running, and the tree is clean."""

from __future__ import annotations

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
    ):
        assert f'self-test {rule}: 1 violation(s), want 1: ok' in done.stdout


def test_the_engine_tree_has_no_device_test_that_passes_by_not_running():
    done = _run()
    assert done.returncode == 0, done.stdout


def test_a_server_crate_test_that_reads_an_input_directly_is_caught():
    planted = ROOT / 'engine' / 'crates' / 'op_media' / 'tests' / 'zz_planted_direct_read.rs'
    planted.write_text(
        '#[test]\nfn a() { let _ = std::env::var("OP_MEDIA_LIST"); }\n', encoding='utf-8'
    )
    try:
        done = _run()
    finally:
        planted.unlink()
    assert done.returncode == 1, done.stdout
    assert 'zz_planted_direct_read.rs:2: reads the environment directly' in done.stdout
