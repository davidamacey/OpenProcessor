"""The hang limit of one test in the round (audit 28 Dec 2026, L1 and L2): every track runs at once, and offline and
database tests that fit their limit alone went red at it. The commit gate keeps pyproject's 120 s."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.scripts.test_round_sh import command_lines, run_round, sandbox


if TYPE_CHECKING:
    from pathlib import Path

__all__ = ['sandbox']  # the fixture, used by name


def test_the_round_gives_the_offline_and_database_tests_a_longer_limit(sandbox: Path) -> None:
    done = run_round(
        sandbox, '--dry-run', '--only', 'py-offline,py-db,py-db-events', check_returncode=True
    )
    # the database tiers' command is a script text, quoted as one word: its backslashes are the plan's
    runs = {
        line.split(']')[0].lstrip('['): line.replace('\\', '')
        for line in command_lines(done.stdout)
        if line.split()[1] == 'pytest:'
    }
    assert sorted(runs) == ['py-db', 'py-db-events', 'py-offline']
    assert '--timeout 600' in runs['py-offline']
    assert '--timeout=1200' in runs['py-db']
    assert '--timeout=1200' in runs['py-db-events']
