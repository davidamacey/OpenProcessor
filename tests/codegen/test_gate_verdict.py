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
sys.path.insert(0, str(DEV))  # the scripts of scripts/dev import each other by name, as they do run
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
    listed = 'no region profile\tcovered-by:live-writes\tthe harness serves none\n'
    # the covering tier is not in the run: the line alone does not make the skip legitimate
    code, out = run(tmp_path, '--junit', str(f), skips=listed)
    assert code == 4
    assert 'covering tier live-writes was not run' in out
    cover = junit(tmp_path / 'live-writes.xml', [('tests.t', 'test_b', 'ok', '')])
    assert run(tmp_path, '--junit', str(f), str(cover), skips=listed)[0] == 0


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
    listed = 'never skipped\tcovered-by:other\tnothing matches this\n'
    assert run(tmp_path, '--junit', str(f), skips=listed)[0] == 0
    code, out = run(tmp_path, '--junit', str(f), '--stale', skips=listed)
    assert code == 1
    assert 'stale skip-list entry' in out


def test_a_skip_entry_without_a_reason_is_misuse(tmp_path):
    f = junit(tmp_path / 'a.xml', [('t', 'ok', 'ok', '')])
    assert run(tmp_path, '--junit', str(f), skips='just a regex\n')[0] == 2
    assert run(tmp_path, '--junit', str(f), skips='regex\tcovered-by:x\t\n')[0] == 2
    assert (
        run(tmp_path, '--junit', str(f), skips='regex\tflaky\tbecause\n')[0] == 2
    )  # not a condition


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
    assert gv.gate_skips.load_skip_list(DEV / 'gate_skips.txt')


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


def test_a_skip_is_covered_only_when_the_covering_tier_passed_the_same_test(tmp_path):
    simulator = junit(
        tmp_path / 'ios-sim.xml',
        [('HdrUITests', 'testA', 'skipped', 'no display'), ('T', 'ok', 'ok', '')],
    )
    listed = 'HdrUITests::testA\tcovered-by:ios-device\tneeds a phone\n'
    both = [str(simulator)]
    device_ok = junit(tmp_path / 'ios-device.xml', [('HdrUITests', 'testA', 'ok', '')])
    assert run(tmp_path, '--junit', *both, str(device_ok), skips=listed)[0] == 0
    device_skips = junit(tmp_path / 'ios-device.xml', [('HdrUITests', 'testA', 'skipped', 'x')])
    code, out = run(tmp_path, '--junit', *both, str(device_skips), skips=listed)
    assert code == 4
    assert 'ios-device did not pass the same test' in out
    device_other = junit(tmp_path / 'ios-device.xml', [('HdrUITests', 'testB', 'ok', '')])
    assert run(tmp_path, '--junit', *both, str(device_other), skips=listed)[0] == 4


def test_a_covering_line_can_name_a_different_covering_test(tmp_path):
    sweep = junit(
        tmp_path / 'fe-live.xml',
        [
            ('e2e.sweep', 'test_route[video]', 'skipped', 'covered by the writes tier'),
            ('e2e.sweep', 'test_route[home]', 'ok', ''),
        ],
    )
    listed = 'test_route\\[video\\]\tcovered-by:fe-live-writes=test_video_page\tthe writes tier\n'
    writes = junit(tmp_path / 'fe-live-writes.xml', [('e2e.live', 'test_video_page', 'ok', '')])
    assert run(tmp_path, '--junit', str(sweep), str(writes), skips=listed)[0] == 0
    wrong = junit(tmp_path / 'fe-live-writes.xml', [('e2e.live', 'test_other', 'ok', '')])
    assert run(tmp_path, '--junit', str(sweep), str(wrong), skips=listed)[0] == 4


TIERS = """
[[tier]]
name = "py-offline"
kind = "pytest"
select = "pyproject"
paths = ["tests/"]
round = "cpu-a"
ci = "ci.yml#pytest"
junit = "py-offline.xml"

[[tier]]
name = "rust-host"
kind = "nextest"
select = "profile=default"
round = "cpu-a"
ci = "none: not in CI yet"
junit = "rust-host"

[[tier]]
name = "mutation"
kind = "script"
select = "weekly"
round = "none: a mutation score is a trend, not a tier"
ci = "frontend-mutation.yml#mutation"
junit = "mutation.xml"
"""


def round_dir(tmp_path: Path) -> Path:
    out = tmp_path / 'round'
    (out / 'rust-host').mkdir(parents=True)
    junit(out / 'py-offline.xml', [('tests.test_a', 'test_x', 'ok', '')])
    junit(out / 'rust-host' / 'a.xml', [('op_x', 'one', 'ok', '')])
    junit(out / 'rust-host' / 'b.xml', [('op_x', 'two', 'ok', '')])
    (out / 'ids_py-offline.txt').write_text('tests/test_a.py::test_x\n')
    (out / 'ids_rust-host.txt').write_text('op_x::one\nop_x::two\n')
    (tmp_path / 'tiers.toml').write_text(TIERS)
    return out


def run_round(tmp_path: Path, out: Path, *extra: str) -> tuple[int, str]:
    return run(tmp_path, '--round', str(out), '--tiers', str(tmp_path / 'tiers.toml'), *extra)


def test_a_round_reads_every_tier_the_round_runs_and_passes(tmp_path):
    code, out = run_round(tmp_path, round_dir(tmp_path))
    assert code == 0, out
    assert 'py-offline' in out
    assert 'rust-host' in out
    assert 'mutation' not in out  # round = "none: ..."


def test_a_full_round_does_not_expect_a_tier_that_runs_on_request(tmp_path):
    out = round_dir(tmp_path)
    (tmp_path / 'tiers.toml').write_text(
        TIERS + '\n[[tier]]\nname = "speed"\nkind = "script"\nselect = "all"\nround = "speed"\n'
        'on_request = true\nci = "none: times a shared host"\njunit = "speed.xml"\n'
    )
    code, text = run_round(tmp_path, out)
    assert code == 0, text
    assert 'speed' not in text


def test_a_tier_without_a_junit_is_not_run_and_exit_4(tmp_path):
    out = round_dir(tmp_path)
    (out / 'py-offline.xml').unlink()
    code, text = run_round(tmp_path, out)
    assert code == 4
    assert 'py-offline: unreadable junit file' in text or 'py-offline: NOT RUN' in text
    code, text = run_round(tmp_path, out, '--only', 'rust-host')
    assert code == 0, text


def test_a_folder_tier_with_no_xml_is_not_run(tmp_path):
    out = round_dir(tmp_path)
    for f in (out / 'rust-host').glob('*.xml'):
        f.unlink()
    code, text = run_round(tmp_path, out)
    assert code == 4
    assert 'rust-host: NOT RUN' in text


def test_a_pytest_or_nextest_tier_must_record_what_it_selected(tmp_path):
    out = round_dir(tmp_path)
    (out / 'ids_rust-host.txt').unlink()
    code, text = run_round(tmp_path, out)
    assert code == 4
    assert 'no ids file ids_rust-host.txt' in text


def test_a_selected_id_that_never_ran_is_caught_in_a_round(tmp_path):
    out = round_dir(tmp_path)
    (out / 'ids_rust-host.txt').write_text('op_x::one\nop_x::two\nop_x::three\n')
    code, text = run_round(tmp_path, out)
    assert code == 4
    assert '1 collected test(s) never ran' in text


def test_the_round_option_names_an_unknown_tier_as_misuse(tmp_path):
    assert run_round(tmp_path, round_dir(tmp_path), '--only', 'mutation')[0] == 2


def test_gate_skips_names_prints_literal_names_with_the_separator(tmp_path):
    names = tmp_path / 'skips.txt'
    names.write_text(
        'HdrUITests::testA\tcovered-by:ios-device\tneeds a phone\n'
        'LiveTextUITests::testB\tcovered-by:ios-device\tneeds a phone\n'
        'other\tcovered-by:x\tr\n'
    )
    done = subprocess.run(
        [sys.executable, str(DEV / 'gate_skips.py'), '--names', 'covered-by:ios-device',
         '--sep', '/', '--file', str(names)],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 0
    assert done.stdout.split() == ['HdrUITests/testA', 'LiveTextUITests/testB']
    names.write_text('Hdr.*\tcovered-by:ios-device\tneeds a phone\n')
    refused = subprocess.run(
        [sys.executable, str(DEV / 'gate_skips.py'), '--names', 'covered-by:ios-device',
         '--file', str(names)],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert refused.returncode == 2
    assert 'not a literal test name' in refused.stderr


# -- the partition and the exit codes of a round -----------------------------------------------------------------


def test_a_test_in_two_tiers_is_red_even_when_both_ran_it(tmp_path):
    out = round_dir(tmp_path)
    junit(out / 'rust-host' / 'a.xml', [('op_x', 'one', 'ok', ''), ('op_x', 'two', 'ok', '')])
    (out / 'ids_py-offline.txt').write_text('tests/test_a.py::test_x\nop_x::one\n')
    junit(out / 'py-offline.xml', [('tests.test_a', 'test_x', 'ok', ''), ('op_x', 'one', 'ok', '')])
    code, text = run_round(tmp_path, out)
    assert code == 1, text
    assert 'partition: 1 test(s) are in tiers py-offline and rust-host' in text


def write_universe(out: Path, pytest_ids: str, nextest_ids: str) -> None:
    (out / 'ids_universe-pytest.txt').write_text(pytest_ids)
    (out / 'ids_universe-nextest.txt').write_text(nextest_ids)


def test_a_collected_test_that_no_tier_selects_is_not_measured(tmp_path):
    out = round_dir(tmp_path)
    write_universe(
        out, 'tests/test_a.py::test_x\ntests/test_a.py::test_lost\n', 'op_x::one\nop_x::two\n'
    )
    code, text = run_round(tmp_path, out, '--partition')
    assert code == 4, text
    assert '1 pytest test(s) are in no tier' in text
    assert 'tests.test_a::test_lost' in text


def test_a_rust_test_that_no_tier_selects_is_not_measured(tmp_path):
    out = round_dir(tmp_path)
    write_universe(out, 'tests/test_a.py::test_x\n', 'op_x::one\nop_x::two\nop_x::ignored\n')
    code, text = run_round(tmp_path, out, '--partition')
    assert code == 4, text
    assert '1 nextest test(s) are in no tier' in text


def test_a_partition_that_holds_passes(tmp_path):
    out = round_dir(tmp_path)
    write_universe(out, 'tests/test_a.py::test_x\n', 'op_x::one\nop_x::two\n')
    assert run_round(tmp_path, out, '--partition')[0] == 0


def test_the_partition_is_not_proven_without_the_universe_of_a_full_round(tmp_path):
    code, text = run_round(tmp_path, round_dir(tmp_path), '--partition')
    assert code == 4
    assert 'partition not proven: ids_universe-pytest.txt was not written' in text


def test_a_runner_that_exited_non_zero_over_a_clean_report_is_red(tmp_path):
    out = round_dir(tmp_path)
    status = tmp_path / 'status.tsv'
    status.write_text('py-offline\t3\ta\tb\nrust-host\t0\ta\tb\n')
    code, text = run_round(tmp_path, out, '--status', str(status))
    assert code == 1, text
    assert 'py-offline: the runner exited 3 but its report shows no failure' in text


def test_the_last_status_line_of_a_tier_counts(tmp_path):
    out = round_dir(tmp_path)
    status = tmp_path / 'status.tsv'
    status.write_text('py-offline\t3\ta\tb\npy-offline\t0\ta\tb\n')
    assert run_round(tmp_path, out, '--status', str(status))[0] == 0


def test_the_tree_after_the_round_must_be_clean_too(tmp_path):
    out = round_dir(tmp_path)
    head = tmp_path / 'head.txt'
    head.write_text('abc123 subject\ndirty: 0\ndirty-after: 2\n')
    code, text = run_round(tmp_path, out, '--head-file', str(head), '--require-clean')
    assert code == 1
    assert 'dirty-after: 2' in text


def test_a_playwright_tier_must_record_its_ids_like_a_pytest_one():
    assert 'playwright' in gv.IDS_REQUIRED_KINDS


FEATURE_TIERS = (
    TIERS
    + """
[[tier]]
name = "py-live-burn"
kind = "pytest"
select = "live_burn"
paths = ["tests/live"]
round = "stack-gpu"
ci = "none: needs NVENC"
needs = ["feature:outbound-covers"]
junit = "py-live-burn.xml"
"""
)


def feature_root(tmp_path: Path, *, enabled: bool) -> Path:
    root = tmp_path / 'tree'
    (root / 'src' / 'domain').mkdir(parents=True)
    (root / 'src' / 'domain' / 'redaction.py').write_text(
        f'from typing import Final\n\nOUTBOUND_COVERS_ENABLED: Final = {enabled}\n'
    )
    return root


def test_a_tier_of_a_disabled_feature_is_a_named_exclusion_not_a_pass(tmp_path):
    out = round_dir(tmp_path)
    (tmp_path / 'tiers.toml').write_text(FEATURE_TIERS)
    root = feature_root(tmp_path, enabled=False)
    code, text = run_round(tmp_path, out, '--root', str(root))
    assert code == 0, text
    assert (
        'EXCLUDED py-live-burn: outbound covers are off in this release '
        '(src/domain/redaction.py OUTBOUND_COVERS_ENABLED)'
    ) in text
    assert 'PASS' in text


def test_the_same_tier_is_judged_when_the_feature_is_on(tmp_path):
    out = round_dir(tmp_path)
    (tmp_path / 'tiers.toml').write_text(FEATURE_TIERS)
    root = feature_root(tmp_path, enabled=True)
    code, text = run_round(tmp_path, out, '--root', str(root))
    assert code == 4, text
    assert 'EXCLUDED' not in text
    assert 'py-live-burn: NOT RUN' in text


# -- a Rust test one tier's selection leaves out is accounted to the tier that runs it -----------------------------

RUN_IGNORED = 'Skipped: test does not match the run-ignored option'
DEFAULT_FILTER = "Skipped: test is filtered out by the profile's default-filter"
OWNED_TIERS = (
    TIERS
    + """
[[tier]]
name = "rust-gpu-device"
kind = "nextest"
select = "profile=gpu-device"
round = "gpu0"
ci = "none: needs a card"
junit = "rust-gpu-device.xml"

[[tier]]
name = "native-parity-real"
kind = "script"
select = "all"
round = "gpu0"
ci = "none: needs a card"
junit = "native-parity-real.xml"
"""
)
# Real names: the writer is a row of scripts/native_parity/real_models.toml, the child's parent is named by its
# `#[ignore = "child of ..."]` in engine/crates/gpu_track/tests/device.rs.
WRITER = 'yolors::real_model_host::a_real_model_on_the_host_writes_its_rows'
CHILD = 'gpu_track::device::driver_call_rounds'
PARENT = (
    'gpu_track::device',
    'a_steady_state_round_creates_no_event_and_waits_for_its_stream_once',
)


def owned_round(tmp_path: Path, *, device: str = 'ok', parity: str = 'ok') -> Path:
    """RR13's rust-host: a device test, a writer and a child listed as skipped by the host profile."""
    out = round_dir(tmp_path)
    (tmp_path / 'tiers.toml').write_text(OWNED_TIERS)
    junit(
        out / 'rust-host' / 'b.xml',
        [
            ('op_x', 'two', 'ok', ''),
            ('gpu_frame', 'cuda::tests::a_2d_memset_writes_its_rows_only', 'skipped', RUN_IGNORED),
            ('yolors::real_model_host', WRITER.rsplit('::', 1)[1], 'skipped', RUN_IGNORED),
            ('gpu_track::device', 'driver_call_rounds', 'skipped', RUN_IGNORED),
        ],
    )
    junit(
        out / 'rust-gpu-device.xml',
        [
            ('gpu_frame', 'cuda::tests::a_2d_memset_writes_its_rows_only', device, 'boom'),
            (*PARENT, 'ok', ''),
        ],
    )
    (out / 'ids_rust-gpu-device.txt').write_text(
        f'gpu_frame::cuda::tests::a_2d_memset_writes_its_rows_only\n{"::".join(PARENT)}\n'
    )
    junit(
        out / 'native-parity-real.xml',
        [('native_parity_real', 'yolo11s-detect-host', parity, 'bar')],
    )
    return out


def test_a_rust_test_the_tier_did_not_select_is_accounted_to_the_tier_that_ran_it(tmp_path):
    code, text = run_round(tmp_path, owned_round(tmp_path))
    assert code == 0, text
    assert 'not on the list' not in text


def test_a_left_out_test_the_owning_tier_did_not_pass_is_not_measured(tmp_path):
    code, text = run_round(tmp_path, owned_round(tmp_path, device='skipped'))
    assert code == 4, text
    assert (
        'rust-host: skipped, left to rust-gpu-device, which did not pass it: '
        'gpu_frame::cuda::tests::a_2d_memset_writes_its_rows_only'
    ) in text


def test_a_writer_is_left_to_native_parity_real_and_needs_its_rows_passed(tmp_path):
    code, text = run_round(tmp_path, owned_round(tmp_path, parity='failure'))
    assert code == 1, text
    assert (
        f'rust-host: skipped, left to native-parity-real, which did not pass it: {WRITER}' in text
    )
    partial = tmp_path / 'partial'
    out = owned_round(partial)
    (out / 'native-parity-real.xml').unlink()
    code, text = run_round(partial, out, '--only', 'rust-host', 'rust-gpu-device')
    assert code == 4, text
    assert (
        f'rust-host: skipped, left to native-parity-real, which this round did not run: {WRITER}'
        in text
    )


def test_a_child_is_accounted_to_the_tier_that_passed_its_parent(tmp_path):
    out = owned_round(tmp_path)
    junit(
        out / 'rust-gpu-device.xml',
        [
            ('gpu_frame', 'cuda::tests::a_2d_memset_writes_its_rows_only', 'ok', ''),
            (*PARENT, 'failure', 'x'),
        ],
    )
    code, text = run_round(tmp_path, out)
    assert code == 1, text
    assert f'rust-host: skipped, left to rust-gpu-device, which did not pass it: {CHILD}' in text


def test_a_left_out_test_that_no_tier_selects_is_still_not_measured(tmp_path):
    out = owned_round(tmp_path)
    junit(
        out / 'rust-host' / 'b.xml',
        [('op_x', 'two', 'ok', ''), ('op_s3', 's3_tests::a_put', 'skipped', DEFAULT_FILTER)],
    )
    code, text = run_round(tmp_path, out)
    assert code == 4, text
    assert (
        f'rust-host: skipped, selected by no tier of this round: op_s3::s3_tests::a_put ({DEFAULT_FILTER})'
        in text
    )


def test_the_partition_counts_a_writer_and_a_child_as_their_tiers_tests(tmp_path):
    out = owned_round(tmp_path)
    write_universe(
        out,
        'tests/test_a.py::test_x\n',
        f'op_x::one\nop_x::two\ngpu_frame::cuda::tests::a_2d_memset_writes_its_rows_only\n{"::".join(PARENT)}\n'
        f'{WRITER}\n{CHILD}\n',
    )
    code, text = run_round(tmp_path, out, '--partition')
    assert code == 0, text
    write_universe(
        out,
        'tests/test_a.py::test_x\n',
        'op_x::one\nop_x::two\nyolors::real_model_host::not_a_writer\n',
    )
    code, text = run_round(tmp_path, out, '--partition')
    assert code == 4, text
    assert '1 nextest test(s) are in no tier' in text


def test_a_failed_build_item_is_red_until_a_later_row_of_it_passes(tmp_path):
    out = round_dir(tmp_path)
    status = out / 'status.tsv'
    status.write_text('build-scan\t1\n')
    code, text = run_round(tmp_path, out, '--status', str(status))
    assert code == 1, text
    assert 'build-scan: the build exited 1' in text
    status.write_text('build-scan\t1\nbuild-scan\t0\n')
    code, text = run_round(tmp_path, out, '--status', str(status))
    assert code == 0, text
