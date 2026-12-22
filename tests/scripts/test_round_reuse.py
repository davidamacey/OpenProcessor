"""`round.sh` runs a tier only when its content has no recorded green result (`scripts/test/lib/round_reuse.sh`)."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_real import (
    REPO,
    Round,
    count_test_runs,
    make_executable,
    rnd,
    status_codes,
)
from tests.scripts.test_round_sh import command_lines, run_round, sandbox, tier_headers


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['rnd', 'sandbox']

pytestmark = pytest.mark.timeout(900)


def commit(root: Path, rel: str, text: str) -> str:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)
    git = ['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'x'], check=True)
    return subprocess.run(
        [*git, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True
    ).stdout.strip()


def new_out(rnd: Round, name: str) -> None:
    """Another round folder; the images of the sandbox count as built in it."""
    rnd.out = rnd.out.parent / name
    (rnd.out / '.built').mkdir(parents=True)
    (rnd.out / '.built' / 'images').write_text('')


@pytest.fixture
def green(rnd: Round) -> Round:
    """A round of py-image that passed, on a host whose image facts can be named."""
    rnd.inputs.write_text('OP_R3_OS_REFRESH=2026-12-01\n')
    fake = (rnd.bin / 'docker').read_text()
    version = 'if [[ $1 == version ]]; then echo 29.0.0; exit 0; fi\n'
    make_executable(rnd.bin / 'docker', fake.replace('#!/bin/bash\n', '#!/bin/bash\n' + version, 1))
    done = rnd.run('--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr
    assert list((rnd.root / '.claude/cache/tiers/py-image').glob('*/record.json'))
    return rnd


def last_row(rnd: Round, tier: str) -> list[str]:
    rows = [ln.split('\t') for ln in (rnd.out / 'status.tsv').read_text().splitlines()]
    return [r for r in rows if r[0] == tier][-1]


def test_a_later_round_reuses_the_result_and_names_its_head(green: Round) -> None:
    proven = (green.out / 'head.txt').read_text().split()[0]
    commit(green.root, 'docs/note.md', 'x')
    new_out(green, 'second')
    done = green.run('--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr
    assert count_test_runs(green, 'py-image.xml') == 1
    assert last_row(green, 'py-image')[1:4] == ['0', 'reused', proven]
    assert 'PASS' in (green.out / 'verdict.txt').read_text()
    again = green.run('--only', 'py-image')
    assert again.returncode == 0, again.stdout + again.stderr
    assert count_test_runs(green, 'py-image.xml') == 1


@pytest.mark.parametrize('path', ['src/x.py', 'new_folder/x'])
def test_a_change_the_tier_reads_or_nobody_knows_runs_it(green: Round, path: str) -> None:
    commit(green.root, path, 'x = 1\n')
    new_out(green, 'second')
    done = green.run('--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr
    assert count_test_runs(green, 'py-image.xml') == 2
    assert path in done.stderr


@pytest.mark.parametrize('flags', [('--no-reuse',), ('--scan', 'always'), ('--true-fresh',)])
def test_a_forced_and_a_final_round_run_everything(green: Round, flags: tuple[str, ...]) -> None:
    new_out(green, 'second')
    done = green.run('--only', 'py-image', *flags)
    assert 'reused:' not in done.stdout
    assert count_test_runs(green, 'py-image.xml') == 2


def test_a_red_ends_the_older_green_and_is_never_recorded(green: Round) -> None:
    new_out(green, 'second')
    assert green.run('--only', 'py-image', '--no-reuse', FAKE_MODE='fail').returncode == 1
    new_out(green, 'third')
    done = green.run('--only', 'py-image')
    assert 'reused:' not in done.stdout
    assert count_test_runs(green, 'py-image.xml') == 3
    assert status_codes(green.out)['py-image'] == '0'


# -- the plan -------------------------------------------------------------------------------------------------------

STUB = """import sys
if 'plan' in sys.argv:
    for tier in {green!r}:
        if tier in sys.argv:
            print(tier, 'a' * 40, '2026-12-22T00:00:00+00:00', 'k', sep='\\t')
"""


def plant(root: Path, *green: str) -> None:
    (root / 'scripts/test/tier_reuse.py').write_text(STUB.format(green=green))


def test_no_stack_no_build_and_no_covered_hook_for_reused_tiers(sandbox: Path) -> None:
    plant(sandbox, 'rust-host', 'py-live')
    out = run_round(
        sandbox, '--dry-run', '--only', 'precommit,rust-host,py-live', check_returncode=True
    ).stdout
    assert tier_headers(out) == ['precommit']
    assert not [ln for ln in command_lines(out) if 'op-r3-live' in ln and '[cleanup]' not in ln]
    assert '[build-' not in out
    hooks = next(ln for ln in command_lines(out) if ln.startswith('[precommit] all-files'))
    assert 'cargo-clippy' in hooks, 'the green rust-host has covered its hooks'


def test_a_full_round_still_proves_the_partition(sandbox: Path) -> None:
    names = tier_headers(run_round(sandbox, '--dry-run', check_returncode=True).stdout)
    plant(sandbox, *names)
    out = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    ran = [ln for ln in out.splitlines() if ln.startswith('== tier ') and ' NOT RUN: ' not in ln]
    assert not ran
    assert '== build item partition' in out
    assert '== build item archive-cpu' in out
    assert '== build item images' not in out


def test_an_install_that_is_kept_is_brought_up(sandbox: Path) -> None:
    plant(sandbox, 'acceptance', 'py-offline')
    args = ('--dry-run', '--only', 'acceptance,py-offline', '--keep', 'inst-op-r3-inst')
    assert tier_headers(run_round(sandbox, *args, check_returncode=True).stdout) == ['acceptance']


def test_the_reuse_library_is_part_of_the_harness_every_tier_reads() -> None:
    assert (REPO / 'scripts/test/lib/round_reuse.sh').is_file()
