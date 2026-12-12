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


def _unexpected_skips(tmp_path: Path, skipped: list[str], counted: int) -> int:
    document = _skip_document(tmp_path, skipped)
    return int(_lib(f'unexpected_skips "{document}" {counted}', tmp_path)[0])


def _device_only_skips(tmp_path: Path) -> list[str]:
    return _lib('printf "%s\\n" "${DEVICE_ONLY_SKIPS[@]}"', tmp_path)


def test_the_four_device_only_skips_are_named_and_exist_in_the_swift_sources(
    tmp_path: Path,
) -> None:
    named = _device_only_skips(tmp_path)
    assert len(named) == 4
    skipping_files = [p for p in UI_TESTS.rglob('*.swift') if 'XCTSkip' in p.read_text()]
    declared = {
        f'{p.stem}/{test}'
        for p in skipping_files
        for test in re.findall(r'func (test\w+)\(\) throws', p.read_text())
    }
    assert set(named) <= declared, set(named) - declared


def test_the_named_device_only_skips_are_no_unexpected_skip_on_a_simulator(tmp_path: Path) -> None:
    named = _device_only_skips(tmp_path)
    assert _unexpected_skips(tmp_path, named, 4) == 0


def test_any_other_skip_stays_a_failure(tmp_path: Path) -> None:
    named = _device_only_skips(tmp_path)
    assert _unexpected_skips(tmp_path, [*named, 'BackupUITests/testSomething'], 5) == 1
    assert _unexpected_skips(tmp_path, ['BackupUITests/testSomething'], 1) == 1


def test_a_skip_the_document_does_not_name_is_unexpected(tmp_path: Path) -> None:
    named = _device_only_skips(tmp_path)
    assert _unexpected_skips(tmp_path, named[:3], 4) == 1, 'one skip is counted but not named'


def test_a_device_run_allows_no_skip(tmp_path: Path) -> None:
    runner = (SCRIPTS / 'test.sh').read_text()
    assert '"$([[ -n $DEVICE_UDID ]] || echo simulator)"' in runner
