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
