"""`_ios_junit` of scripts/test/lib/round_mac.sh on the files an iOS run brings back from the Mac.

RR3 (17 Dec): the function called junit_from_xcresult.py with flags it does not take, so the iOS tiers
recorded rc=0 with no junit file behind them. These tests run the function itself (not a dry run) on the
converter's recorded-shape fixture, with the round's `stepn` replaced by a stand-in that runs the command and
keeps the first failure, as `_step` does.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET  # nosec B405  reads a file this test wrote
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / 'tests' / 'fixtures' / 'xcresult' / 'ui_tests.json'

HARNESS = r"""
set -u
TIER_RC=0
stepn() { shift 2; "$@"; local rc=$?; ((rc != 0 && TIER_RC == 0)) && TIER_RC=$rc; return 0; }
source scripts/test/lib/round_mac.sh
_ios_junit ios-unit-ui.xml
echo "TIER_RC=$TIER_RC"
"""


def run_ios_junit(out: Path) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        'PY': sys.executable,
        'OUT': str(out),
        'CUR_TIER': 'ios-unit-ui',
        'DRY': '0',
    }
    return subprocess.run(
        ['bash', '-c', HARNESS],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_every_group_document_is_converted_and_merged_into_the_tier_file(tmp_path: Path) -> None:
    results = tmp_path / 'ios-unit-ui.d'
    results.mkdir()
    shutil.copy(FIXTURE, results / 'ui.tests.json')
    done = run_ios_junit(tmp_path)
    assert 'TIER_RC=0' in done.stdout, done.stderr
    root = ET.parse(tmp_path / 'ios-unit-ui.xml').getroot()
    names = {(case.get('classname'), case.get('name')) for case in root.iter('testcase')}
    assert ('HdrUITests', 'testAnHdrSampleOnAFreeNetworkShowsInHighDynamicRange') in names
    assert ('BrowseUITests', 'testGridOpens') in names


def test_a_run_that_brought_no_tests_document_back_fails_the_tier(tmp_path: Path) -> None:
    (tmp_path / 'ios-unit-ui.d').mkdir()
    done = run_ios_junit(tmp_path)
    assert 'TIER_RC=0' not in done.stdout
    assert 'TIER_RC=1' in done.stdout
    assert not (tmp_path / 'ios-unit-ui.xml').exists()


GRADLE_HARNESS = HARNESS.replace('_ios_junit ios-unit-ui.xml', '_gradle_junit android.xml')

SUITE_XML = (
    '<testsuite name="s" tests="1" failures="0" errors="0" skipped="0">'
    '<testcase classname="GridTest" name="opens"/></testsuite>\n'
)

SUMMARISE_HARNESS = r"""
set -euo pipefail
die() { echo "$1" >&2; exit "$2"; }
eval "$(sed -n '/^summarise()/,/^}/p' phone/android/scripts/lib.sh)"
summarise unit "$SUITE_DIR"
"""


def run_bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', script],
        cwd=REPO,
        env={**os.environ, 'PY': sys.executable, 'DRY': '0', **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_an_android_group_leaves_its_result_files_in_the_results_folder(tmp_path: Path) -> None:
    suite = tmp_path / 'intermediates' / 'results'
    suite.mkdir(parents=True)
    (suite / 'TEST-grid.xml').write_text(SUITE_XML)
    results = tmp_path / 'out' / 'android-screens.d'
    results.mkdir(parents=True)
    done = run_bash(SUMMARISE_HARNESS, SUITE_DIR=str(suite), OP_RESULTS_DIR=str(results))
    assert done.returncode == 0, done.stderr
    assert (results / 'test-results' / 'unit' / 'TEST-grid.xml').read_text() == SUITE_XML
    merged = run_bash(GRADLE_HARNESS, OUT=str(results.parent), CUR_TIER='android-screens')
    assert 'TIER_RC=0' in merged.stdout, merged.stderr
    root = ET.parse(results.parent / 'android.xml').getroot()
    assert ('GridTest', 'opens') in {
        (c.get('classname'), c.get('name')) for c in root.iter('testcase')
    }


def test_an_android_run_that_brought_no_result_file_back_fails_the_tier(tmp_path: Path) -> None:
    (tmp_path / 'android-screens.d').mkdir()
    done = run_bash(GRADLE_HARNESS, OUT=str(tmp_path), CUR_TIER='android-screens')
    assert 'TIER_RC=1' in done.stdout, done.stdout + done.stderr
    assert not (tmp_path / 'android.xml').exists()
