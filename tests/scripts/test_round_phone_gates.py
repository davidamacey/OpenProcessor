"""Tiers ``ios-gate`` and ``android-gate`` of the test round: what they plan, what a failed step leaves out, and what
the preflight asks of the Mac. Dry runs and the runner functions with their steps replaced: no ssh, no install."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET  # nosec B405  reads a file this test wrote
from pathlib import Path

import pytest

from scripts.dev._phone_gate_report import PLATFORMS, gate_steps
from tests.scripts.test_round_sh import command_lines, make_sandbox, run_round, tier_headers


REPO = Path(__file__).resolve().parents[2]
STEPS = ['seed', 'old', 'account', 'gate', 'junit', 'remove-inputs']


def bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', script],
        cwd=REPO,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture(scope='module')
def plan(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = make_sandbox(tmp_path_factory.mktemp('phone') / 'repo')
    only = 'py-install-cli,ios-gate,android-gate,transcript-real,ios-unit-ui'
    return run_round(root, '--dry-run', '--only', only, check_returncode=True).stdout


def steps_of(plan: str, tier: str) -> dict[str, str]:
    lines = [line for line in command_lines(plan) if line.startswith(f'[{tier}] ')]
    return {line.split()[1].rstrip(':'): line for line in lines}


@pytest.mark.parametrize('platform', PLATFORMS)
def test_a_gate_tier_runs_its_steps_on_the_fresh_install(plan: str, platform: str) -> None:
    tier = f'{platform}-gate'
    steps = steps_of(plan, tier)
    assert list(steps) == STEPS
    assert f'seed --platform {platform}' in steps['seed']
    assert '--project op-r3-inst' in steps['gate']
    assert f'--platform {platform}' in steps['junit']
    assert f'{tier}.work' in steps['remove-inputs']
    # the Mac one run at a time, with the lock the mac track's runs take
    lock = next(w for w in steps['gate'].split() if w.endswith('/.mac.lock'))
    assert lock in steps['old']
    assert lock in steps_of(plan, 'ios-unit-ui')['mac-build']


def test_the_gates_run_while_the_fresh_install_is_up(plan: str) -> None:
    order = [t for t in tier_headers(plan) if t != 'ios-unit-ui']
    assert order == ['py-install-cli', 'ios-gate', 'android-gate', 'transcript-real']


# The runner function itself: `stepn` records the label and runs only the junit step (the real one) and the removal.
HARNESS = r"""
set -u
TIER_RC=0
stepn() {
    local label=$1
    shift 2
    echo "step $label"
    local rc=0
    case $label in
        junit | remove-inputs) "$@" || rc=$? ;;
        "$FAIL_STEP") rc=1 ;;
    esac
    ((rc != 0 && TIER_RC == 0)) && TIER_RC=$rc
    return 0
}
tier_get() { echo "$CUR_TIER.xml"; }
INST_DIR() { echo "$OUT/inst/fresh"; }
keys_dir() { echo "$OUT/keys/$1"; }
inst_cw_url() { echo https://localhost:5284; }
source scripts/test/lib/round_mac.sh
"tier_${CUR_TIER//-/_}"
echo "TIER_RC=$TIER_RC"
"""


def run_tier(out: Path, tier: str, fail: str = '') -> tuple[list[str], str]:
    done = bash(
        HARNESS,
        OUT=str(out),
        CUR_TIER=tier,
        FAIL_STEP=fail,
        PY=sys.executable,
        MAIN_ROOT=str(out),
        MAC_HOST='mac',
    )
    assert done.returncode == 0, done.stderr
    ran = [line.split()[1] for line in done.stdout.splitlines() if line.startswith('step ')]
    return ran, done.stdout.splitlines()[-1]


@pytest.mark.parametrize('platform', PLATFORMS)
def test_a_gate_tier_whose_run_left_no_steps_is_red_with_every_step(
    tmp_path: Path, platform: str
) -> None:
    ran, verdict = run_tier(tmp_path, f'{platform}-gate')
    assert ran == STEPS
    assert verdict == 'TIER_RC=1'
    cases = list(ET.parse(tmp_path / f'{platform}-gate.xml').getroot().iter('testcase'))
    assert [c.get('name') for c in cases] == gate_steps(platform)
    assert all(c.find('failure') is not None for c in cases)


@pytest.mark.parametrize(
    ('failed', 'ran'),
    [
        ('seed', ['seed', 'junit', 'remove-inputs']),
        ('old', ['seed', 'old', 'junit', 'remove-inputs']),
        ('account', ['seed', 'old', 'account', 'junit', 'remove-inputs']),
        ('gate', STEPS),
    ],
)
def test_a_failed_step_leaves_out_what_needs_it_and_keeps_the_verdict_and_the_removal(
    tmp_path: Path, failed: str, ran: list[str]
) -> None:
    work = tmp_path / 'ios-gate.work' / 'account'
    work.mkdir(parents=True)
    (work / 'account.json').write_text('{}')
    done, verdict = run_tier(tmp_path, 'ios-gate', failed)
    assert done == ran
    assert verdict == 'TIER_RC=1'
    assert not work.exists()


PREFLIGHT = r"""
set -u
tier_selected() { [[ " $SELECTED " == *" $1 "* ]]; }
source scripts/test/lib/round_preflight.sh
ssh() { local last=${*: -1}; [[ $last == true || $last != *"$MISSING"* ]]; }
pf_mac
echo "fails=$PREFLIGHT_FAILS"
"""


@pytest.mark.parametrize(
    ('tier', 'missing', 'said'),
    [
        ('ios-gate', 'xcodegen', 'iOS simulator runtime'),
        ('android-gate', 'system-images', 'Android 16 system image'),
        ('ios-gate', 'system-images', ''),
        ('android-gate', 'xcodegen', ''),
    ],
)
def test_the_preflight_names_what_a_gate_lacks_on_the_mac(
    tier: str, missing: str, said: str
) -> None:
    done = bash(PREFLIGHT, SELECTED=tier, MISSING=missing, MAC_HOST='mac')
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f'fails={1 if said else 0}'
    assert said in done.stderr
