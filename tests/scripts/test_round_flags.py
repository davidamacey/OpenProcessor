"""The flags of `scripts/test/round.sh` that choose what a round does: named tier sets, the round's own tier list,
known reds, the named phases. Dry runs on a scratch copy of the script (`test_round_sh`); nothing here runs a tier.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_sh import (
    ROUND_TIERS,
    SCRIPTS,
    command_lines,
    run_round,
    sandbox,
    tier_headers,
)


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


# -- known reds -----------------------------------------------------------------------------------------------


def plant_known_red(sandbox: Path, row: str) -> None:
    table = sandbox / 'scripts' / 'test' / 'known_red.tsv'
    table.write_text(table.read_text() + row + '\n')


def test_the_dry_run_names_a_known_red_tier_and_runs_nothing_of_it(sandbox: Path) -> None:
    plant_known_red(sandbox, 'py-offline\tthe walk test is timing dependent\tfix-load-tests')
    done = run_round(sandbox, '--dry-run', '--only', 'py-offline', check_returncode=True)
    assert '== tier py-offline NOT RUN: known red: the walk test is timing dependent' in done.stdout
    assert not [ln for ln in command_lines(done.stdout) if ln.startswith('[py-offline] pytest')]


def test_a_final_round_refuses_to_start_while_a_tier_is_known_red(sandbox: Path) -> None:
    args = ('--dry-run', '--scan', 'always', '--only', 'py-offline')
    env = next(ln for ln in run_round(sandbox, *args).stdout.splitlines() if ln.startswith('env: '))
    assert env.endswith(' ROUND_SCAN=always')
    plant_known_red(sandbox, 'py-db\treason\tfix-load-tests')
    done = run_round(sandbox, *args)
    assert done.returncode == 3
    assert 'known_red.tsv' in done.stderr
    assert run_round(sandbox, '--dry-run', '--scan', 'never').returncode == 2


@pytest.mark.parametrize(
    'row', ['py-offline only-a-reason', 'no-such-tier\treason\tlane', 'py-db\t\tlane']
)
def test_a_malformed_known_red_row_stops_the_round(sandbox: Path, row: str) -> None:
    plant_known_red(sandbox, row)
    done = run_round(sandbox, '--dry-run', '--only', 'py-offline')
    assert done.returncode == 3
    assert 'known_red.tsv' in done.stderr


def test_every_committed_known_red_row_names_a_round_tier_a_reason_and_a_lane() -> None:
    rows = [
        ln.split('\t')
        for ln in (SCRIPTS / 'known_red.tsv').read_text(encoding='utf-8').splitlines()
        if ln and not ln.startswith('#')
    ]
    names = {t['name'] for t in ROUND_TIERS}
    assert all(len(r) == 3 and r[0] in names and all(r) for r in rows)


def test_the_snapshot_folder_reaches_the_round_environment(sandbox: Path) -> None:
    args = ('--dry-run', '--only', 'py-offline', '--snapshot-from')
    done = run_round(sandbox, *args, str(sandbox / 'scripts'), check_returncode=True)
    env = next(ln for ln in done.stdout.splitlines() if ln.startswith('env: '))
    assert env.endswith(f' ROUND_SNAPSHOT_FROM={sandbox / "scripts"}')
    assert run_round(sandbox, *args, str(sandbox / 'gone')).returncode == 2


# -- the named phases ---------------------------------------------------------------------------------------------


def test_the_dry_run_of_the_cleanup_phase_runs_no_tier(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--phase', 'cleanup', check_returncode=True)
    assert '[cleanup] teardown:' in done.stdout
    assert '[cleanup] images:' in done.stdout
    assert not tier_headers(done.stdout)
    assert '[verdict]' not in done.stdout


def test_an_unknown_phase_and_a_name_keep_cannot_hold_are_misuses(sandbox: Path) -> None:
    unknown = run_round(sandbox, '--dry-run', '--phase', 'speed-up')
    assert unknown.returncode == 2
    assert 'cleanup' in unknown.stderr
    kept = run_round(sandbox, '--dry-run', '--keep', 'op-r3-live')
    assert kept.returncode == 2
    assert '--keep' in kept.stderr


def test_help_names_the_round_flags(sandbox: Path) -> None:
    text = run_round(sandbox, '--help', check_returncode=True).stdout
    for option in ('--set', '--scan', '--keep', '--final', '--resume-green', '--snapshot-from'):
        assert option in text, option
    assert 'cleanup' in text
