"""The CI jobs that the tier list (``scripts/test/tiers.toml``) names exist, and the test jobs fail on an unlisted skip.

A tier's ``ci`` field is ``<workflow>#<job>``; a job renamed in a workflow without the tier list would leave
the round and CI disagreeing about which job runs the tier.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from _tiers import tiers_module


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / '.github' / 'workflows'
TIERS = tiers_module().load()
CI_JOBS = [
    (tier.name, *tier.ci.split(' ')[0].split('#', 1))
    for tier in TIERS
    if not tier.ci.startswith('none')
]
STRICT_JOBS = ('pytest', 'db', 'families', 'native')


@pytest.mark.parametrize(('tier', 'workflow', 'job'), CI_JOBS)
def test_the_job_a_tier_names_exists(tier: str, workflow: str, job: str) -> None:
    jobs = yaml.safe_load((WORKFLOWS / workflow).read_text())['jobs']
    assert job in jobs, f'tier {tier} names {workflow}#{job}, which has no such job'


def test_the_android_job_leaves_the_screens_whose_references_are_not_in_git_to_the_round() -> None:
    jobs = yaml.safe_load((WORKFLOWS / 'phone-android.yml').read_text())['jobs']
    runs = [step.get('run', '') for step in jobs['test']['steps']]
    assert 'phone/android/scripts/test.sh --device --skip-screens' in runs
    tier = next(t for t in TIERS if t.name == 'android-screens')
    assert tier.ci.startswith('none')
    assert tier.in_round


@pytest.mark.parametrize('job', STRICT_JOBS)
def test_a_python_test_job_runs_strict(job: str) -> None:
    jobs = yaml.safe_load((WORKFLOWS / 'ci.yml').read_text())['jobs']
    assert str(jobs[job]['env']['OP_GATE_STRICT']) == '1'


def test_a_rust_tier_job_runs_nextest_with_its_profile() -> None:
    job = 'rust-s3'
    jobs = yaml.safe_load((WORKFLOWS / 'ci.yml').read_text())['jobs']
    runs = ' '.join(step.get('run', '') for step in jobs[job]['steps'])
    tier = next(t for t in TIERS if t.ci == f'ci.yml#{job}')
    profile = re.search(r'profile=(\S+)', tier.select)
    features = re.search(r'features=(\S+)', tier.select)
    assert profile
    assert features
    assert 'cargo nextest run' in runs
    assert f'--profile {profile.group(1)}' in runs
    assert f'--features {features.group(1)}' in runs
