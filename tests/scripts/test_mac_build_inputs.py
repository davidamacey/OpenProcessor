"""`scripts/dev/mac_build.sh --input NAME=DIR` and the Android screens tier that uses it. Dry runs only: no ssh."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.scripts.test_round_sh import make_sandbox, run_round


REPO = Path(__file__).resolve().parents[2]
MAC_BUILD = REPO / 'scripts' / 'dev' / 'mac_build.sh'


def mac_build(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', str(MAC_BUILD), '--dry-run', *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_the_dry_run_plan_shows_each_input_and_where_it_lands(tmp_path: Path) -> None:
    done = mac_build('--input', f'refs={tmp_path}', 'lane-x', 'phone/android/scripts/test.sh')
    assert done.returncode == 0, done.stderr
    assert f'input:     refs from {tmp_path} to ~/op-build/lane-x/inputs/refs' in done.stdout


@pytest.mark.parametrize('spec', ['Bad=/tmp', 'no-equals', '-x=/tmp', 'a b=/tmp', '=/tmp'])
def test_a_bad_input_name_is_refused(spec: str) -> None:
    done = mac_build('--input', spec, 'lane-x')
    assert done.returncode == 2
    assert 'input' in done.stderr


def test_a_missing_input_folder_is_refused(tmp_path: Path) -> None:
    done = mac_build('--input', f'refs={tmp_path / "gone"}', 'lane-x')
    assert done.returncode == 2
    assert 'not a folder' in done.stderr


def test_a_file_is_not_an_input_folder(tmp_path: Path) -> None:
    (tmp_path / 'f').write_text('x')
    done = mac_build('--input', f'refs={tmp_path / "f"}', 'lane-x')
    assert done.returncode == 2


def test_the_same_input_name_twice_is_refused(tmp_path: Path) -> None:
    done = mac_build('--input', f'refs={tmp_path}', '--input', f'refs={tmp_path}', 'lane-x')
    assert done.returncode == 2
    assert 'twice' in done.stderr


def test_the_android_screens_tier_ships_its_references_as_an_input(tmp_path: Path) -> None:
    """A dry run reads no inputs file, so the folder after `=` is empty here; the name and the relative path are the point."""
    root = make_sandbox(tmp_path / 'repo')
    done = run_round(root, '--dry-run', '--only', 'android-screens', check_returncode=True)
    line = next(ln for ln in done.stdout.splitlines() if 'phone/android/scripts/test.sh' in ln)
    assert '--input android_refs=' in line
    assert line.index('--input') < line.index('r3-android-screens')
    assert '--references ../inputs/android_refs' in line


def test_the_android_tiers_split_the_screens_from_the_rest(tmp_path: Path) -> None:
    """The device tier carries no references, so it must skip the screen check the screens tier owns."""
    root = make_sandbox(tmp_path / 'repo')
    done = run_round(root, '--dry-run', '--only', 'android-unit-core-device', check_returncode=True)
    line = next(ln for ln in done.stdout.splitlines() if 'phone/android/scripts/test.sh' in ln)
    assert '--device --skip-screens' in line
    script = (REPO / 'phone/android/scripts/test.sh').read_text()
    assert '--screens-only)' in script
    assert '--skip-screens)' in script
