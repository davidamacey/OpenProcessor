"""The flags of `scripts/test/round.sh` that choose what a round does: named tier sets, the round's own tier list,
known reds, the named phases. Dry runs on a scratch copy of the script (`test_round_sh`); nothing here runs a tier.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from tests.scripts.test_round_sh import run_round, sandbox, tier_headers


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['sandbox']


# -- named tier sets ------------------------------------------------------------------------------------------


def test_a_named_set_plans_exactly_its_tiers(sandbox: Path) -> None:
    names = subprocess.run(
        ['python3', str(sandbox / 'scripts' / 'test' / 'tiers.py'), 'set', 'rr14'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    done = run_round(sandbox, '--dry-run', '--set', 'rr14', check_returncode=True)
    assert sorted(tier_headers(done.stdout)) == sorted(names)


def test_an_unknown_set_and_a_set_beside_only_are_misuses(sandbox: Path) -> None:
    unknown = run_round(sandbox, '--dry-run', '--set', 'no-such-set')
    assert unknown.returncode == 2
    assert 'no set named no-such-set' in unknown.stderr
    both = run_round(sandbox, '--dry-run', '--set', 'rr14', '--only', 'py-offline')
    assert both.returncode == 2
    assert '--set and --only' in both.stderr


# -- the round's own tier list --------------------------------------------------------------------------------


def verdict_line(stdout: str) -> str:
    return next(ln for ln in stdout.splitlines() if ln.startswith('[verdict] '))


def test_a_bare_phase_4_of_a_full_round_still_proves_the_partition(sandbox: Path) -> None:
    """A full round records itself as full: judged on every tier, stale skip lines and partition too."""
    out = sandbox.parent / 'out'
    out.mkdir()
    (out / 'tiers.txt').write_text('# full round\npy-offline\npy-db\n')
    args = ('--dry-run', '--phase', '4', '--out', str(out))
    line = verdict_line(run_round(sandbox, *args, check_returncode=True).stdout)
    assert '--stale --partition' in line
    assert '--only' not in line
    (out / 'tiers.txt').write_text('py-offline\npy-db\n')
    line = verdict_line(run_round(sandbox, *args, check_returncode=True).stdout)
    assert line.endswith('--only py-offline py-db ')
    assert '--partition' not in line
