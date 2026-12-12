"""Which iOS UI test classes run where (the screen sweep is simulator-only by design).

``screens.sh`` takes the screen images on simulators; ``test.sh`` on a phone cabled to the build host leaves that
sweep out, because it launches the app once per screen, state and text size and a device launch costs 10 to
100 s. Both scripts name the sweep classes through ``screenshot_test_args`` in ``lib.sh``; these tests run that
shell function (bash, no Mac needed) and check it against the Swift sources and the two scripts.
"""

from __future__ import annotations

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
