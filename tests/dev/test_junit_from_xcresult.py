"""The xcresult converter (scripts/dev/junit_from_xcresult.py) on a recorded-shape JSON fixture.

The fixture has the shape `xcrun xcresulttool get test-results tests` writes and
`phone/ios/scripts/lib.sh:skipped_tests` parses (`testNodes`, `nodeType`, `result`). A recording of a real
run replaces it in pass 3 (the Mac track writes `<label>.tests.json` for every group).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'dev' / 'junit_from_xcresult.py'
FIXTURE = ROOT / 'tests' / 'fixtures' / 'xcresult' / 'ui_tests.json'
VERDICT = ROOT / 'scripts' / 'dev' / 'gate_verdict.py'

spec = importlib.util.spec_from_file_location('junit_from_xcresult', SCRIPT)
assert spec is not None
assert spec.loader is not None
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)


def convert(tmp_path: Path, document: object | None = None) -> subprocess.CompletedProcess[str]:
    source = tmp_path / 'run.tests.json'
    source.write_text(json.dumps(document) if document is not None else FIXTURE.read_text())
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(source), '-o', str(tmp_path / 'ios.xml')],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip


def test_each_test_case_becomes_a_testcase_named_class_and_test(tmp_path):
    assert convert(tmp_path).returncode == 0
    root = conv.ET.parse(tmp_path / 'ios.xml').getroot()
    cases = {(c.get('classname'), c.get('name')): c for c in root.iter('testcase')}
    assert set(cases) == {
        ('BrowseUITests', 'testGridOpens'),
        ('BrowseUITests', 'testOfflineReopen'),
        ('BrowseUITests', 'testSlowFirstLaunch'),
        ('HdrUITests', 'testAnHdrSampleOnAFreeNetworkShowsInHighDynamicRange'),
    }
    failed = cases[('BrowseUITests', 'testOfflineReopen')].find('failure')
    assert failed is not None
    assert 'the cached grid is empty' in failed.get('message', '')
    skipped = cases[('HdrUITests', 'testAnHdrSampleOnAFreeNetworkShowsInHighDynamicRange')]
    assert 'needs an HDR display' in skipped.find('skipped').get('message', '')
    ok = cases[('BrowseUITests', 'testGridOpens')]
    assert list(ok) == []
    assert ok.get('time') == '4.200'
    assert list(cases[('BrowseUITests', 'testSlowFirstLaunch')]) == []  # Xcode reports it as passed


def test_a_result_that_is_not_a_known_one_is_an_error_never_a_pass(tmp_path):
    document = json.loads(FIXTURE.read_text())
    case = document['testNodes'][0]['children'][0]['children'][0]['children'][0]
    case['result'] = 'Not Run'
    assert convert(tmp_path, document).returncode == 0
    root = conv.ET.parse(tmp_path / 'ios.xml').getroot()
    first = next(root.iter('testcase'))
    assert first.find('error') is not None


def test_a_document_with_no_test_case_is_not_measured_and_a_bad_file_is_misuse(tmp_path):
    done = convert(tmp_path, {'testNodes': [{'nodeType': 'Test Plan', 'children': []}]})
    assert done.returncode == 4
    assert not (tmp_path / 'ios.xml').exists()
    (tmp_path / 'bad.json').write_text('{')
    bad = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path / 'bad.json'), '-o', str(tmp_path / 'x.xml')],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert bad.returncode == 2


@pytest.mark.parametrize(('device_result', 'verdict_code'), [('passed', 0), ('skipped', 4)])
def test_the_verdict_judges_the_converted_device_only_skip_by_the_device_tier(
    tmp_path, device_result, verdict_code
):
    document = json.loads(FIXTURE.read_text())
    suites = document['testNodes'][0]['children'][0]['children']
    suites[0]['children'] = suites[0]['children'][:1]  # keep the one passing browse test
    assert convert(tmp_path, document).returncode == 0
    simulator = tmp_path / 'ios-sim.xml'
    (tmp_path / 'ios.xml').rename(simulator)
    name = 'testAnHdrSampleOnAFreeNetworkShowsInHighDynamicRange'
    inner = '<skipped message="no display"/>' if device_result == 'skipped' else ''
    device = tmp_path / 'ios-device.xml'
    device.write_text(
        '<testsuites><testsuite name="d">'
        f'<testcase classname="HdrUITests" name="{name}">{inner}</testcase>'
        '<testcase classname="Other" name="testOk"/></testsuite></testsuites>'
    )
    skips = tmp_path / 'skips.txt'
    skips.write_text(f'HdrUITests::{name}\tcovered-by:ios-device\tneeds a phone\n')
    done = subprocess.run(
        [sys.executable, str(VERDICT), '--junit', str(simulator), str(device), '--skips', str(skips)],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == verdict_code, done.stdout
