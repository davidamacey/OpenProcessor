"""scripts/dev/audit_advisories.sh: a broken download is tried again, a finding is not, and pip resolves what the pins
ask for."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'dev' / 'audit_advisories.sh'
BROKEN = "ERROR:pip_audit._cli:Failed to install packages: ('Connection broken: IncompleteRead')"
FOUND = 'Found 23 known vulnerabilities in 1 package\\nurllib3 1.23 PYSEC-2019-132 1.24.2'


def _audit(
    tmp_path: Path, says: str, good_from_try: int
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """The script with a pip-audit that prints `says` and fails for the test requirements until that try."""
    calls = tmp_path / 'calls'
    shim = tmp_path / 'pip-audit'
    shim.write_text(
        '#!/bin/bash\n'
        f'echo "$*" >> {calls}\n'
        '[[ $* == *requirements-test.txt ]] || exit 0\n'
        f'(( $(grep -c requirements-test.txt {calls}) >= {good_from_try} )) && exit 0\n'
        f'printf "{says}\\n"; exit 1\n'
    )
    shim.chmod(0o755)
    env = {**os.environ, 'PATH': f'{tmp_path}:{os.environ["PATH"]}', 'AUDIT_RETRY_SECONDS': '0'}
    done = subprocess.run(
        ['bash', str(SCRIPT), 'pip'],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done, calls.read_text().splitlines()


def _of_test_file(calls: list[str]) -> int:
    return sum('requirements-test.txt' in call for call in calls)


def test_a_broken_download_is_tried_again(tmp_path: Path) -> None:
    done, calls = _audit(tmp_path, BROKEN, good_from_try=3)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _of_test_file(calls) == 3


@pytest.mark.parametrize(('says', 'tries'), [(BROKEN, 3), (FOUND, 1)])
def test_a_lasting_failure_and_a_finding_stay_red(tmp_path: Path, says: str, tries: int) -> None:
    done, calls = _audit(tmp_path, says, good_from_try=99)
    assert done.returncode == 1
    assert _of_test_file(calls) == tries


def test_pip_resolves_the_packages_that_only_another_one_asks_for(tmp_path: Path) -> None:
    """With `--disable-pip` requests 2.19.1 alone hides its urllib3 1.23 (tried on 31 Dec 2026: 10 findings of 37)."""
    _, calls = _audit(tmp_path, BROKEN, good_from_try=1)
    assert calls
    assert not [call for call in calls if '--disable-pip' in call]
