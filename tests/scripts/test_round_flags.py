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
