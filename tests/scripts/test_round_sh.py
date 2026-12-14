"""The test round script (`scripts/test/round.sh`): its plan, its refusals and its JUnit helper.

Nothing here runs a tier. `--dry-run` prints every command and touches nothing; the real-mode cases stop at the
preconditions (a dirty tree, a wrong head) before any step. Each planted case copies `scripts/test/` into a
scratch git repository so the plant never touches the checkout.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / 'scripts' / 'test'
TIERS = tomllib.loads((SCRIPTS / 'tiers.toml').read_text(encoding='utf-8'))['tier']
ROUND_TIERS = [t for t in TIERS if not t['round'].startswith('none:')]


def run_round(
    root: Path, *args: str, check_returncode: bool = False, cargo_root: bool = True
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != 'ROUND_CARGO_ROOT'}
    if cargo_root:
        env['ROUND_CARGO_ROOT'] = str(root / 'cargo')
    done = subprocess.run(
        ['bash', str(root / 'scripts' / 'test' / 'round.sh'), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if check_returncode:
        assert done.returncode == 0, done.stderr
    return done


def make_sandbox(root: Path) -> Path:
    """A git repository holding a copy of scripts/test, with one commit and a VERSION file."""
    shutil.copytree(
        SCRIPTS, root / 'scripts' / 'test', ignore=shutil.ignore_patterns('__pycache__')
    )
    # what round.sh reads besides scripts/test: the version, the pytest -m expression, the image table
    (root / 'VERSION').write_text('9.9.9\n')
    shutil.copy(REPO / 'pyproject.toml', root / 'pyproject.toml')
    (root / 'scripts' / 'lib').mkdir()
    shutil.copy(
        REPO / 'scripts' / 'lib' / 'image_keys.sh', root / 'scripts' / 'lib' / 'image_keys.sh'
    )
    git = ['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run([*git[:3], 'init', '-q', str(root)], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run(
        [*git, '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'sandbox'], check=True
    )
    return root


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return make_sandbox(tmp_path / 'repo')


def tier_headers(stdout: str) -> list[str]:
    return [line.split()[2] for line in stdout.splitlines() if line.startswith('== tier ')]


def command_lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith('[') and ': cd ' in line]


@pytest.fixture(scope='module')
def full_plan(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The dry run of a whole round, made once for the read-only checks."""
    root = tmp_path_factory.mktemp('plan') / 'repo'
    make_sandbox(root)
    return run_round(root, '--dry-run', check_returncode=True).stdout


def test_the_dry_run_plans_every_tier_of_a_round_once(full_plan: str) -> None:
    assert sorted(tier_headers(full_plan)) == sorted(t['name'] for t in ROUND_TIERS)
    assert len(tier_headers(full_plan)) == len(set(tier_headers(full_plan)))


def test_every_step_of_the_plan_has_a_numeric_timeout(full_plan: str) -> None:
    """GNU timeout exits 125 on a bad duration, which would make the tier NOT RUN every time."""
    for line in command_lines(full_plan):
        command = line.split(' && ', 1)[1]
        assert re.match(r'timeout --kill-after=60 [0-9]+ ', command), line


def test_the_dry_run_prints_no_command_line_twice(full_plan: str) -> None:
    lines = command_lines(full_plan)
    assert len(lines) > 60
    assert len(lines) == len(set(lines))


def test_every_pytest_tier_selects_what_tiers_toml_says(full_plan: str) -> None:
    for tier in ROUND_TIERS:
        if tier['kind'] == 'pytest':
            expected = subprocess.run(
                ['python3', str(SCRIPTS / 'tiers.py'), 'marker', tier['name']],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            lines = [
                ln.replace('\\', '')
                for ln in command_lines(full_plan)
                if ln.startswith(f'[{tier["name"]}] ')
            ]
            assert any(expected in ln for ln in lines), tier['name']


def test_the_image_tests_use_the_image_names_of_the_release_table(full_plan: str) -> None:
    line = next(ln for ln in command_lines(full_plan) if ln.startswith('[py-image] pytest'))
    assert 'OP_API_IMAGE=op-local/openprocessor:9.9.9-r3-' in line
    assert 'OP_TRAINER_IMAGE=op-local/openprocessor-trainer:' in line
    assert 'openprocessor-api' not in full_plan


def test_every_pytest_and_nextest_tier_records_its_ids_for_the_verdict(full_plan: str) -> None:
    """The verdict marks a pytest or nextest tier without an ids file NOT MEASURED."""
    for tier in ROUND_TIERS:
        if tier['kind'] in ('pytest', 'nextest'):
            ids = f'ids_{tier["name"]}.txt'
            collected = f'gate_collect_ids.sh {tier["name"]} ' in full_plan.replace('\\', '')
            assert ids in full_plan or collected or tier['name'] == 'py-export', tier['name']


def test_only_runs_the_tier_and_the_builds_it_needs(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'rust-db', check_returncode=True)
    assert tier_headers(done.stdout) == ['rust-db']
    built = [ln.split()[-1] for ln in done.stdout.splitlines() if ln.startswith('== build item ')]
    assert sorted(built) == ['archive-db', 'archive-postgres-image']


def test_only_a_tier_with_no_build_has_no_phase_0(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'py-offline', check_returncode=True)
    assert tier_headers(done.stdout) == ['py-offline']
    assert '== phase 0' not in done.stdout


def test_a_stack_tier_brings_its_stack_up_and_down(sandbox: Path) -> None:
    out = run_round(sandbox, '--dry-run', '--only', 'py-live-s3', check_returncode=True).stdout
    order = [ln for ln in out.splitlines() if ln.startswith(('== stage ', '== tier '))]
    assert order == [
        '== stage stack-s3-up',
        '== tier py-live-s3 (track stack-live, needs: images,harness:op-r3-s3)',
        '== stage stack-s3-down',
    ]


def test_an_unknown_tier_is_a_misuse(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'no-such-tier')
    assert done.returncode == 2
    assert 'unknown tier' in done.stderr


def test_help_names_every_option(sandbox: Path) -> None:
    text = run_round(sandbox, '--help', check_returncode=True).stdout
    for option in (
        '--out',
        '--expect-head',
        '--inputs',
        '--only',
        '--phase',
        '--mac-host',
        '--dry-run',
    ):
        assert option in text


def test_the_round_skips_the_hooks_of_the_tiers_it_runs(sandbox: Path) -> None:
    both = run_round(
        sandbox, '--dry-run', '--only', 'precommit,rust-host', check_returncode=True
    ).stdout
    skip = next(ln for ln in command_lines(both) if ln.startswith('[precommit] all-files'))
    for hook in ('cargo-fmt', 'cargo-clippy', 'cargo-test', 'cargo-deny-advisories'):
        assert hook in skip
    alone = run_round(sandbox, '--dry-run', '--only', 'precommit', check_returncode=True).stdout
    assert 'SKIP=' in alone
    assert 'cargo-fmt' not in alone


def test_every_hook_a_tier_covers_is_a_hook_of_the_config() -> None:
    config = (REPO / '.pre-commit-config.yaml').read_text(encoding='utf-8')
    for tier in TIERS:
        for hook in tier.get('covers_hooks', []):
            assert f'id: {hook}\n' in config, (tier['name'], hook)


def test_a_planted_tier_without_a_function_stops_the_plan(sandbox: Path) -> None:
    toml = sandbox / 'scripts' / 'test' / 'tiers.toml'
    toml.write_text(
        toml.read_text()
        + '\n[[tier]]\nname = "planted"\nkind = "script"\nselect = "all"\npaths = []\nround = "cpu-a"\n'
        + 'ci = "none: planted"\nneeds = []\njunit = "planted.xml"\ncovers_hooks = []\n'
    )
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 3
    assert 'tier planted has no runner function tier_planted' in done.stderr


def test_a_planted_tier_on_an_unknown_track_is_an_error(sandbox: Path) -> None:
    toml = sandbox / 'scripts' / 'test' / 'tiers.toml'
    toml.write_text(
        toml.read_text()
        + '\n[[tier]]\nname = "py-offline-twin"\nkind = "pytest"\nselect = "pyproject"\npaths = ["tests/"]\n'
        + 'round = "cpu-z"\nci = "none: planted"\nneeds = []\njunit = "twin.xml"\ncovers_hooks = []\n'
    )
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_host.sh'
    lib.write_text(lib.read_text() + '\ntier_py_offline_twin() { :; }\n')
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 1
    assert 'cpu-z' in done.stderr


def test_a_tier_its_track_never_runs_is_an_error(sandbox: Path) -> None:
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_host.sh'
    lib.write_text(lib.read_text().replace('    tier_run py-families\n', ''))
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 1
    assert (
        'tier py-families (track cpu-c) is in tiers.toml but its track does not run it'
        in done.stderr
    )


def test_a_planted_repeated_command_is_refused(sandbox: Path) -> None:
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_host.sh'
    lib.write_text(
        lib.read_text().replace(
            'tier_py_native() { _pytest 3600; }',
            'tier_py_native() { _pytest 3600; _pytest 3600; }',
        )
    )
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 1
    assert 'the command line is repeated' in done.stderr


def test_a_real_round_refuses_a_dirty_tree(sandbox: Path) -> None:
    (sandbox / 'stray.txt').write_text('x')
    done = run_round(sandbox, '--out', str(sandbox / 'out'))
    assert done.returncode == 3
    assert 'not clean' in done.stderr
    assert not (sandbox / 'out').exists()


def test_a_real_round_refuses_another_head(sandbox: Path) -> None:
    done = run_round(sandbox, '--expect-head', 'deadbeef', '--out', str(sandbox / 'out'))
    assert done.returncode == 3
    assert 'not the expected deadbeef' in done.stderr
    assert not (sandbox / 'out').exists()


# -- round_junit.py ------------------------------------------------------------------------------------------


def junit(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['python3', str(SCRIPTS / 'lib' / 'round_junit.py'), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def cases(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    found: dict[str, Any] = {
        str(c.get('name')): c.find('failure') is not None for c in root.iter('testcase')
    }
    found['__tests__'] = int(root.get('tests', '-1'))
    found['__failures__'] = int(root.get('failures', '-1'))
    return found


def test_a_step_that_failed_is_a_failed_case(tmp_path: Path) -> None:
    out = tmp_path / 'tier.xml'
    assert (
        junit('--out', str(out), '--suite', 't', '--log', 't.log', 'fmt=0', 'clippy=101').returncode
        == 0
    )
    assert cases(out) == {'fmt': False, 'clippy': True, '__tests__': 2, '__failures__': 1}
    assert 'exited 101; see t.log' in out.read_text()


def test_steps_are_appended_to_a_nextest_file_and_its_totals_stay_right(tmp_path: Path) -> None:
    base = tmp_path / 'nextest.xml'
    base.write_text(
        '<testsuites name="nextest-run" tests="2" failures="1" errors="0">'
        '<testsuite name="op_db" tests="2" failures="1"><testcase name="a"/>'
        '<testcase name="b"><failure message="x"/></testcase></testsuite></testsuites>'
    )
    out = tmp_path / 'tier.xml'
    assert (
        junit(
            '--out', str(out), '--suite', 'rust-host', '--base', str(base), 'doctests=1'
        ).returncode
        == 0
    )
    assert cases(out) == {
        'a': False,
        'b': True,
        'doctests': True,
        '__tests__': 3,
        '__failures__': 2,
    }


def test_junit_files_are_merged(tmp_path: Path) -> None:
    one, two = tmp_path / 'one.xml', tmp_path / 'two.xml'
    one.write_text('<testsuite name="a" tests="1" failures="0"><testcase name="x"/></testsuite>')
    two.write_text(
        '<testsuites><testsuite name="b" tests="1" failures="1" errors="0">'
        '<testcase name="y"><failure message="m"/></testcase></testsuite></testsuites>'
    )
    out = tmp_path / 'merged.xml'
    assert (
        junit('--out', str(out), '--suite', 'android', '--merge', str(one), str(two)).returncode
        == 0
    )
    assert cases(out) == {'x': False, 'y': True, '__tests__': 2, '__failures__': 1}


def test_a_step_without_an_exit_code_is_a_misuse(tmp_path: Path) -> None:
    done = junit('--out', str(tmp_path / 'x.xml'), '--suite', 't', 'fmt')
    assert done.returncode == 2
    assert 'NAME=EXIT_CODE' in done.stderr


def test_a_round_without_a_cargo_cache_folder_stops(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', cargo_root=False)
    assert done.returncode == 3
    assert 'op.cargoScratch' in done.stderr
