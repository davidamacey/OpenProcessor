"""The verdict of a device-test run fails on every way a test can pass without running."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'test' / 'gpu_device_verdict.py'


def _run(tmp_path: Path, suites: dict[str, str], package: str = 'zz', *extra: str):
    """One package's report; ``suites`` maps a suite name to the XML inside it."""
    junit = tmp_path / 'junit.xml'
    body = ''.join(f'<testsuite name="{name}">{xml}</testsuite>' for name, xml in suites.items())
    junit.write_text(f'<testsuites>{body}</testsuites>')
    return subprocess.run(
        [sys.executable, str(SCRIPT), f'{package}={junit}', *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def _device(xml: str) -> dict[str, str]:
    return {'zz::t': xml}


def test_a_clean_run_passes(tmp_path):
    done = _run(tmp_path, _device('<testcase name="a"/>'))
    assert done.returncode == 0, done.stdout
    assert '1 test(s)' in done.stdout


def test_a_missing_input_is_listed_as_not_run_and_fails(tmp_path):
    body = '<testcase name="a"><failure message="missing input OP_REAL_INPUT: a file of inputs"/></testcase>'
    done = _run(tmp_path, _device(body))
    assert done.returncode == 1
    assert 'NOT RUN: missing input OP_REAL_INPUT: a file of inputs' in done.stdout


def test_a_failed_test_fails(tmp_path):
    done = _run(tmp_path, _device('<testcase name="a"><failure message="boom"/></testcase>'))
    assert done.returncode == 1
    assert 'FAILED: zz::t a' in done.stdout


def test_a_skipped_test_fails(tmp_path):
    done = _run(tmp_path, _device('<testcase name="a"><skipped/></testcase>'))
    assert done.returncode == 1
    assert 'SKIPPED (not run)' in done.stdout


def test_the_tests_of_another_package_listed_as_skipped_are_not_findings(tmp_path):
    suites = {
        **_device('<testcase name="a"/>'),
        'gpu_nn::kernels': '<testcase name="b"><skipped/></testcase>',
    }
    assert _run(tmp_path, suites).returncode == 0


def test_a_test_carved_out_to_another_tier_is_not_a_finding_but_any_other_skip_is(tmp_path):
    suites = _device('<testcase name="writer"><skipped/></testcase><testcase name="a"/>')
    assert _run(tmp_path, suites, 'zz', '--carved', 'writer').returncode == 0
    other = _device(
        '<testcase name="writer"><skipped/></testcase><testcase name="b"><skipped/></testcase>'
    )
    done = _run(tmp_path, other, 'zz', '--carved', 'writer')
    assert done.returncode == 1
    assert 'SKIPPED (not run): zz::t b' in done.stdout


def test_a_harness_only_run_carves_out_everything_but_the_writers(tmp_path):
    suites = _device('<testcase name="writer"/><testcase name="a"><skipped/></testcase>')
    assert _run(tmp_path, suites, 'zz', '--carved-except', 'writer').returncode == 0


def test_a_passed_test_that_printed_skipping_fails(tmp_path):
    done = _run(
        tmp_path,
        _device('<testcase name="a"><system-err>skipping: no card</system-err></testcase>'),
    )
    assert done.returncode == 1
    assert 'PASSED BY RETURNING EARLY' in done.stdout


def test_a_gated_target_left_out_fails(tmp_path):
    # yolors' `device_gpu` has required-features; a report without it is a build that left it out.
    done = _run(tmp_path, {'yolors::other': '<testcase name="a"/>'}, 'yolors')
    assert done.returncode == 1
    assert 'TARGET LEFT OUT: yolors::device_gpu' in done.stdout


def test_a_run_with_no_test_fails(tmp_path):
    assert _run(tmp_path, {'zz::t': ''}).returncode == 1


def test_the_reports_merge_into_one_file_of_the_packages_own_suites(tmp_path):
    first, second = tmp_path / 'a.xml', tmp_path / 'b.xml'
    first.write_text(
        '<testsuites><testsuite name="p::x"><testcase name="a"/></testsuite>'
        '<testsuite name="q::y"><testcase name="z"><skipped/></testcase></testsuite></testsuites>'
    )
    second.write_text(
        '<testsuites><testsuite name="q::y"><testcase name="b"/></testsuite></testsuites>'
    )
    out = tmp_path / 'all.xml'
    done = subprocess.run(
        [sys.executable, str(SCRIPT), f'p={first}', f'q={second}', '--merge-out', str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout
    cases = {
        (s.get('name'), c.get('name')) for s in ET.parse(out).getroot().iter('testsuite') for c in s
    }
    assert cases == {('p::x', 'a'), ('q::y', 'b')}


_HOST = '<skipped message="Skipped: test does not match the run-ignored option"/>'


def test_a_host_test_the_run_leaves_to_the_host_tier_is_not_a_finding(tmp_path):
    suites = _device(f'<testcase name="host">{_HOST}</testcase><testcase name="a"/>')
    done = _run(tmp_path, suites)
    assert done.returncode == 0, done.stdout
    assert '1 test(s)' in done.stdout


def test_a_skip_that_is_not_the_run_ignored_choice_is_still_a_finding(tmp_path):
    suites = _device(
        '<testcase name="a"/><testcase name="b"><skipped message="filtered"/></testcase>'
    )
    done = _run(tmp_path, suites)
    assert done.returncode == 1
    assert 'SKIPPED (not run): zz::t b' in done.stdout


def test_the_merged_report_names_neither_the_carved_tests_nor_the_host_tests(tmp_path):
    suites = _device(
        f'<testcase name="host">{_HOST}</testcase>'
        '<testcase name="writer"><skipped/></testcase>'
        '<testcase name="a"/><testcase name="b"/>'
    )
    out = tmp_path / 'merged.xml'
    done = _run(tmp_path, suites, 'zz', '--carved', 'writer', '--merge-out', str(out))
    assert done.returncode == 0, done.stdout
    names = [c.get('name') for c in ET.parse(out).getroot().iter('testcase')]
    assert names == ['a', 'b']
    suite = next(ET.parse(out).getroot().iter('testsuite'))
    assert (suite.get('tests'), suite.get('skipped')) == ('2', '0')


def test_the_unit_tests_of_a_package_library_are_its_own_and_kept_in_the_merged_report(tmp_path):
    # nextest names a library's unit-test binary by the crate alone (`gpu_frame`, no `::<binary>`): RR11 to RR13 ran the
    # five `gpu_frame::cuda::tests` on the card, and the merge dropped them as another package's, so the round saw five
    # collected tests that never ran. A crate whose name only starts with the package's is still another package.
    suites = {
        'zz': '<testcase name="cuda::tests::a"><failure message="boom"/></testcase>',
        'zz_other': '<testcase name="b"><failure message="not ours"/></testcase>',
        **_device('<testcase name="c"/>'),
    }
    done = _run(tmp_path, suites)
    assert done.returncode == 1
    assert 'FAILED: zz cuda::tests::a' in done.stdout
    assert 'zz_other' not in done.stdout
    out = tmp_path / 'merged.xml'
    suites['zz'] = '<testcase name="cuda::tests::a"/>'
    done = _run(tmp_path, suites, 'zz', '--merge-out', str(out))
    assert done.returncode == 0, done.stdout
    assert '2 test(s)' in done.stdout
    cases = {
        (s.get('name'), c.get('name')) for s in ET.parse(out).getroot().iter('testsuite') for c in s
    }
    assert cases == {('zz', 'cuda::tests::a'), ('zz::t', 'c')}
