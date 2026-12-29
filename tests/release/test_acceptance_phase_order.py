"""The order of the acceptance run's phases."""

from __future__ import annotations

import subprocess

from tests.release.test_acceptance_run import SCRIPT


def test_the_installer_phases_follow_the_upgrade_checks_directly() -> None:
    """An upgrade's round must not spend hours in the other phases before it judges the installer on the
    upgraded install, and those phases change what the installer finds (``vlm use``)."""
    done = subprocess.run(
        ['bash', str(SCRIPT), '--list'], check=True, capture_output=True, text=True, timeout=60
    )
    names = [line.split()[0] for line in done.stdout.splitlines() if line.strip()]
    start = names.index('upgrade_carry')
    assert names[start : start + 4] == [
        'upgrade_carry',
        'installer_rerun',
        'installer_repair',
        'installer_upgrade',
    ]
