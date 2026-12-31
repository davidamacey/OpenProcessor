"""Which iOS UI test classes run where (the screen sweep is simulator-only by design).

``screens.sh`` takes the screen images on simulators; ``test.sh`` on a phone cabled to the build host leaves that
sweep out, because it launches the app once per screen, state and text size and a device launch costs 10 to
100 s. Both scripts name the sweep classes through ``screenshot_test_args`` in ``lib.sh``; these tests run that
shell function (bash, no Mac needed) and check it against the Swift sources and the two scripts.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest


IOS = Path(__file__).resolve().parents[2] / 'phone' / 'ios'
UI_TESTS = IOS / 'CropwrightUITests'
SCRIPTS = IOS / 'scripts'


def _lib(call: str, tmp_path: Path) -> list[str]:
    out = subprocess.run(
        ['bash', '-c', f'source "{SCRIPTS / "lib.sh"}"; {call}'],
        env={
            'PATH': '/usr/bin:/bin',
            'OP_DERIVED_DATA': str(tmp_path / 'derived'),
            'OP_RESULTS_DIR': str(tmp_path / 'results'),
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return out.stdout.split()


PHONE = 'com.apple.CoreSimulator.SimDeviceType.iPhone-17'
NEW_PHONE = 'com.apple.CoreSimulator.SimDeviceType.iPhone-19'


def _runtime(name: str, version: str, *types: str, available: bool = True) -> dict[str, object]:
    return {
        'identifier': name,
        'version': version,
        'platform': 'iOS' if name.startswith('iOS') else 'watchOS',
        'isAvailable': available,
        'supportedDeviceTypes': [{'identifier': t} for t in types],
    }


@pytest.mark.parametrize(
    ('device', 'expected'), [(PHONE, ['iOS-27-10']), (NEW_PHONE, ['iOS-27-10-new']), ('none', [])]
)
def test_the_simulator_runtime_is_the_newest_that_runs_the_phone(
    device: str, expected: list[str], tmp_path: Path
) -> None:
    """A build Mac had a second runtime of the same version for one new phone; an iPhone 17 cannot be made on it."""
    listing = tmp_path / 'runtimes.json'
    listing.write_text(
        json.dumps(
            {
                'runtimes': [
                    _runtime('iOS-27-10', '27.10', PHONE),
                    _runtime('iOS-27-2', '27.2', PHONE),
                    _runtime('iOS-28-0', '28.0', PHONE, available=False),
                    _runtime('watchOS-29', '29.0', PHONE),
                    _runtime('iOS-27-10-new', '27.10', NEW_PHONE),
                ]
            }
        )
    )
    assert _lib(f'xcrun() {{ cat {listing}; }}; runtime_id {device}', tmp_path) == expected


def _sweep_classes_in_swift() -> set[str]:
    declared = set()
    for path in UI_TESTS.rglob('*.swift'):
        declared.update(re.findall(r'^final class (\w*ScreenshotTests)\b', path.read_text(), re.M))
    return declared


def test_the_sweep_classes_are_the_screenshot_classes_of_the_swift_sources(tmp_path: Path) -> None:
    named = set(_lib('screenshot_classes', tmp_path))
    assert named == _sweep_classes_in_swift()
    assert len(named) >= 5, 'the sweep has its five known classes'


def test_every_sweep_class_lives_in_the_file_of_its_name() -> None:
    for name in _sweep_classes_in_swift():
        assert list(UI_TESTS.rglob(f'{name}.swift')), f'{name} has no file of its name'


@pytest.mark.parametrize('option', ['-only-testing', '-skip-testing'])
def test_one_xcodebuild_option_per_sweep_class(option: str, tmp_path: Path) -> None:
    args = _lib(f'screenshot_test_args {option}', tmp_path)
    assert sorted(args) == sorted(
        f'{option}:CropwrightUITests/{name}' for name in _sweep_classes_in_swift()
    )


def test_the_parts_of_the_sweep_hold_every_class_once_and_ci_runs_them_all(tmp_path: Path) -> None:
    parts = [_lib(f'screenshot_test_args -only-testing {part}/2', tmp_path) for part in (1, 2)]
    assert all(parts)
    assert sorted(parts[0] + parts[1]) == sorted(
        _lib('screenshot_test_args -only-testing', tmp_path)
    )
    workflow = (IOS.parents[1] / '.github/workflows/phone-ios.yml').read_text()
    assert 'part: [1, 2]' in workflow
    assert '--screens-only --part ${{ matrix.part }}/2' in workflow


def test_screens_runs_the_sweep_and_a_device_run_skips_it() -> None:
    screens = (SCRIPTS / 'screens.sh').read_text()
    runner = (SCRIPTS / 'test.sh').read_text()
    assert 'screenshot_test_args -only-testing' in screens
    assert 'CropwrightUITests/ScreenshotTests' not in screens, (
        'the sweep classes are not listed by hand'
    )
    device_branch = runner.split('if [[ -n $DEVICE_UDID && ${#UI_CLASSES[@]} -eq 0 ]]; then', 1)[
        1
    ].split('fi', 1)[0]
    assert 'screenshot_test_args -skip-testing' in device_branch
    assert '"${skips[@]}"' in device_branch


def _skip_document(tmp_path: Path, skipped: list[str]) -> Path:
    """An xcresulttool ``get test-results tests`` document with these test cases skipped (and one that passed)."""
    cases = [
        {
            'nodeType': 'Test Case',
            'name': f'{name.split("/")[1]}()',
            'nodeIdentifier': f'{name}()',
            'result': 'Skipped',
        }
        for name in skipped
    ]
    cases.append(
        {
            'nodeType': 'Test Case',
            'name': 'testOther()',
            'nodeIdentifier': 'BackupUITests/testOther()',
            'result': 'Passed',
        }
    )
    document = {
        'testNodes': [
            {
                'nodeType': 'Test Plan',
                'children': [{'nodeType': 'UI test bundle', 'children': cases}],
            }
        ]
    }
    path = tmp_path / 'tests.json'
    path.write_text(json.dumps(document))
    return path


def test_the_skipped_tests_are_named_from_the_result_document(tmp_path: Path) -> None:
    named = ['HdrUITests/testOne', 'LiveTextUITests/testTwo']
    document = _skip_document(tmp_path, named)
    assert _lib(f'skipped_tests "{document}"', tmp_path) == named


FAKE_XCRUN = """#!/usr/bin/env python3
import json
import os
import sys

kind = sys.argv[4]  # xcrun xcresulttool get test-results <summary|tests> --path <bundle>
if kind == 'summary':
    print(json.dumps(json.loads(os.environ['FAKE_SUMMARY'])))
else:
    print(open(os.environ['FAKE_TESTS']).read())
"""

FAKE_PLUTIL = """#!/usr/bin/env python3
import json
import sys

# plutil -extract <key> raw -o - <file>
print(json.load(open(sys.argv[-1]))[sys.argv[2]])
"""


def _summarise(
    tmp_path: Path, *, skipped: list[str], failed: int = 0, where: str = ''
) -> tuple[int, str, Path]:
    """Runs ``summarise`` of lib.sh against a fake ``xcrun`` and ``plutil`` that serve one result document."""
    tools = tmp_path / 'bin'
    tools.mkdir(exist_ok=True)
    for name, body in (('xcrun', FAKE_XCRUN), ('plutil', FAKE_PLUTIL)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    document = _skip_document(tmp_path, skipped)
    summary = {
        'totalTestCount': 5,
        'passedTests': 5 - failed - len(skipped),
        'failedTests': failed,
        'skippedTests': len(skipped),
    }
    results = tmp_path / 'results'
    call = 'summarise bundle.xcresult ui'  # uk-ok: the lib.sh function
    done = subprocess.run(
        ['bash', '-c', f'source "{SCRIPTS / "lib.sh"}"; {call} {where}'],
        env={
            'PATH': f'{tools}:/usr/bin:/bin',
            'OP_DERIVED_DATA': str(tmp_path / 'derived'),
            'OP_RESULTS_DIR': str(results),
            'FAKE_SUMMARY': json.dumps(summary),
            'FAKE_TESTS': str(document),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return done.returncode, done.stdout, results


@pytest.mark.parametrize('where', ['', 'simulator'])
def test_every_run_writes_its_test_list_for_the_verdict(tmp_path: Path, where: str) -> None:
    code, _, results = _summarise(tmp_path, skipped=[], where=where)
    assert code == 0
    assert json.loads((results / 'ui.tests.json').read_text())['testNodes']


def test_a_simulator_run_names_each_skip_for_the_verdict(tmp_path: Path) -> None:
    code, out, _ = _summarise(tmp_path, skipped=['HdrUITests/testOne'], where='simulator')
    assert code == 0
    assert 'ui: skipped HdrUITests/testOne' in out


def test_a_device_run_allows_no_skip(tmp_path: Path) -> None:
    code, out, _ = _summarise(tmp_path, skipped=['HdrUITests/testOne'])
    assert code == 1
    assert 'ui: skipped HdrUITests/testOne' in out


@pytest.mark.parametrize('where', ['', 'simulator'])
def test_a_failed_test_fails_the_run_on_a_simulator_and_a_device(
    tmp_path: Path, where: str
) -> None:
    code, _, _ = _summarise(tmp_path, skipped=[], failed=1, where=where)
    assert code == 1


def test_the_simulator_run_writes_its_pictures_where_the_test_needs_them() -> None:
    runner = (SCRIPTS / 'test.sh').read_text()
    simulator_branch = runner.split('UDID=$(sim_create unit', 1)[1].split('\nfi\n', 1)[0]
    assert 'export TEST_RUNNER_OP_SHOT_DIR="$SHOTS"' in simulator_branch
    assert 'sim_info "$UDID"' in simulator_branch
