"""The gate verdict: a run is green only when something was measured (scripts/dev/gate_verdict.py)
and the tier's ids are recorded (scripts/dev/gate_collect_ids.sh)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / 'scripts' / 'dev'
spec = importlib.util.spec_from_file_location('gate_verdict', DEV / 'gate_verdict.py')
assert spec is not None
assert spec.loader is not None
gv = importlib.util.module_from_spec(spec)
sys.modules['gate_verdict'] = gv
spec.loader.exec_module(gv)


def junit(path: Path, cases: list[tuple[str, str, str, str]]) -> Path:
    """`(classname, name, outcome, text)` per case; outcome ok, failure, error or skipped."""
    rows = []
    for cls, name, outcome, text in cases:
        inner = '' if outcome == 'ok' else f'<{outcome} message="{text}">{text}</{outcome}>'
        rows.append(f'<testcase classname="{cls}" name="{name}">{inner}</testcase>')
    path.write_text(f'<testsuites><testsuite name="p">{"".join(rows)}</testsuite></testsuites>')
    return path


def run(tmp_path: Path, *extra: str, skips: str = '') -> tuple[int, str]:
    skip_file = tmp_path / 'skips.txt'
    skip_file.write_text(skips)
    done = subprocess.run(
        [sys.executable, str(DEV / 'gate_verdict.py'), '--skips', str(skip_file), *extra],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done.returncode, done.stdout


def test_a_clean_run_passes(tmp_path):
    f = junit(tmp_path / 'offline.xml', [('tests.test_a', 'test_x', 'ok', '')])
    code, out = run(tmp_path, '--junit', str(f))
    assert code == 0
    assert 'PASS' in out


def test_a_failure_is_exit_1_and_named(tmp_path):
    f = junit(tmp_path / 'offline.xml', [('tests.test_a', 'test_x', 'failure', 'boom')])
    code, out = run(tmp_path, '--junit', str(f))
    assert code == 1
    assert 'FAILED tests.test_a::test_x' in out


def test_a_tier_that_ran_nothing_is_not_measured_exit_4(tmp_path):
    f = junit(tmp_path / 'live.xml', [('tests.live.t', 'test_a', 'skipped', 'backend down')])
    code, out = run(tmp_path, '--junit', str(f))
    assert code == 4
    assert 'zero tests ran' in out


def test_a_skip_outside_the_list_is_not_measured_and_on_the_list_is_fine(tmp_path):
    f = junit(
        tmp_path / 'live.xml',
        [('tests.t', 'test_a', 'ok', ''), ('tests.t', 'test_b', 'skipped', 'no region profile')],
    )
    code, out = run(tmp_path, '--junit', str(f))
    assert code == 4
    assert 'not on the list' in out
    listed = 'no region profile\tthe harness serves none\n'
    assert run(tmp_path, '--junit', str(f), skips=listed)[0] == 0


def test_a_missing_junit_file_is_not_measured(tmp_path):
    code, out = run(tmp_path, '--junit', str(tmp_path))
    assert code == 4
    assert 'no junit file' in out
    broken = tmp_path / 'broken.xml'
    broken.write_text('<testsuites')
    assert run(tmp_path, '--junit', str(broken))[0] == 4


def test_a_failure_wins_over_not_measured(tmp_path):
    f = junit(tmp_path / 'a.xml', [('t', 'f', 'failure', 'x'), ('t', 's', 'skipped', 'why')])
    assert run(tmp_path, '--junit', str(f))[0] == 1


def test_a_stale_skip_entry_fails_only_with_stale(tmp_path):
    f = junit(tmp_path / 'a.xml', [('t', 'ok', 'ok', '')])
    listed = 'never skipped\tnothing matches this\n'
    assert run(tmp_path, '--junit', str(f), skips=listed)[0] == 0
    code, out = run(tmp_path, '--junit', str(f), '--stale', skips=listed)
    assert code == 1
    assert 'stale skip-list entry' in out


def test_a_skip_entry_without_a_reason_is_misuse(tmp_path):
    f = junit(tmp_path / 'a.xml', [('t', 'ok', 'ok', '')])
    assert run(tmp_path, '--junit', str(f), skips='just a regex\n')[0] == 2


def test_a_dirty_tree_or_another_head_fails(tmp_path):
    f = junit(tmp_path / 'a.xml', [('t', 'ok', 'ok', '')])
    head = tmp_path / 'head.txt'
    head.write_text('abc123def456 subject\ndirty: 0\n')
    assert (
        run(tmp_path, '--junit', str(f), '--head-file', str(head), '--expect-head', 'abc123def456')[
            0
        ]
        == 0
    )
    code, out = run(
        tmp_path, '--junit', str(f), '--head-file', str(head), '--expect-head', 'ffffff'
    )
    assert code == 1
    assert 'expected ffffff' in out
    head.write_text('abc123def456 subject\ndirty: 3\n')
    assert (
        run(tmp_path, '--junit', str(f), '--head-file', str(head))[0] == 0
    )  # a dev run may be dirty
    code, out = run(tmp_path, '--junit', str(f), '--head-file', str(head), '--require-clean')
    assert code == 1
    assert 'not clean' in out


def test_collected_ids_that_never_ran_make_the_tier_not_measured(tmp_path):
    f = junit(tmp_path / 'offline.xml', [('tests.test_a', 'test_x[1]', 'ok', '')])
    ids = tmp_path / 'ids.txt'
    ids.write_text('tests/test_a.py::test_x[1]\ntests/test_a.py::TestC::test_y\n')
    code, out = run(tmp_path, '--junit', str(f), '--ids', f'offline={ids}')
    assert code == 4
    assert '1 collected test(s) never ran' in out
    ids.write_text('tests/test_a.py::test_x[1]\n')
    assert run(tmp_path, '--junit', str(f), '--ids', f'offline={ids}')[0] == 0
    ids.write_text('')
    assert (
        'selected zero test ids' in run(tmp_path, '--junit', str(f), '--ids', f'offline={ids}')[1]
    )


@pytest.mark.parametrize(
    ('node', 'expected'),
    [
        ('tests/test_a.py::test_x', 'tests.test_a::test_x'),
        ('tests/db/test_b.py::TestC::test_y[p-1]', 'tests.db.test_b.TestC::test_y[p-1]'),
        # a parameter id may itself hold '::' (wave c4s5: the parity-ledger rows)
        (
            'tests/test_p.py::test_z[tests/old.py::test_a\\t]',
            'tests.test_p::test_z[tests/old.py::test_a\\t]',
        ),
    ],
)
def test_a_node_id_maps_to_the_name_junit_gives(node, expected):
    assert gv.junit_id(node) == expected


def test_the_committed_skip_list_parses():
    gv.load_skip_list(DEV / 'gate_skips.txt')


def test_collect_ids_records_the_tier_and_refuses_an_empty_selection(tmp_path):
    tree = tmp_path / 'tree'
    tree.mkdir()
    (tree / 'test_one.py').write_text('def test_a():\n    pass\n\n\ndef test_b():\n    pass\n')
    out = tmp_path / 'out'
    script = str(DEV / 'gate_collect_ids.sh')
    env = {'GATE_PYTHON': sys.executable, 'PATH': '/usr/bin:/bin'}
    done = subprocess.run(
        [script, 'offline', str(out), str(tree), '-p', 'no:cacheprovider'],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    assert (out / 'ids_offline.txt').read_text().count('::') == 2
    assert (out / 'ids_offline.count').read_text().strip() == '2'
    empty = subprocess.run(
        [script, 'none', str(out), str(tree), '-k', 'no_such_test'],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert empty.returncode == 4
    assert 'NOT MEASURED' in empty.stderr


def test_collect_ids_records_node_ids_when_the_ini_addopts_say_verbose(tmp_path):
    """The repo's pytest addopts carry ``-v``; with the collector's ``-q`` that is verbosity 0, a tree of
    ``<Function ...>`` lines with no node ids (wave c4s4 recorded zero ids for three tiers)."""
    tree = tmp_path / 'tree'
    tree.mkdir()
    (tree / 'pytest.ini').write_text('[pytest]\naddopts = -v --strict-markers\n')
    (tree / 'test_one.py').write_text('def test_a():\n    pass\n')
    out = tmp_path / 'out'
    done = subprocess.run(
        [str(DEV / 'gate_collect_ids.sh'), 'offline', str(out), str(tree)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=tree,
        env={'GATE_PYTHON': sys.executable, 'PATH': '/usr/bin:/bin'},
    )
    assert done.returncode == 0, done.stderr
    assert (out / 'ids_offline.txt').read_text().split() == ['test_one.py::test_a']
