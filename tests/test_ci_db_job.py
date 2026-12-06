"""The CI ``db`` job: the product's Postgres image, ``-m db``, code changes only; and no offline
pytest command of the workflow runs the ``db`` tier.

GitHub Actions service containers pull a published image
(https://docs.github.com/en/actions/using-containerized-services/about-service-containers), so the job
builds the image instead and the test fixture starts it.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / '.github' / 'workflows' / 'ci.yml').read_text())
OFFLINE_EXPRESSION = "-m 'not live and not families and not db and not native'"


def _run_text(job: dict) -> str:
    return '\n'.join(step.get('run', '') for step in job['steps'])


def test_db_job_builds_the_products_postgres_image_before_the_tier() -> None:
    """A service container can only pull, and the product's PostgreSQL (docker/postgres: pgvector plus
    VectorChord) is built, not pulled, so the job builds it first with the fixture's own build and the
    fixture starts its servers from that tag (testcontainers, one per xdist worker)."""
    job = WORKFLOW['jobs']['db']
    assert 'services' not in job
    assert 'OP_TEST_DATABASE_URL' not in job.get('env', {})
    steps = [step.get('run', '') for step in job['steps']]
    build = next(i for i, run in enumerate(steps) if 'ensure_postgres_image' in run)
    tier = next(i for i, run in enumerate(steps) if re.search(r'pytest .*-m db\b', run))
    assert build < tier


def test_db_job_runs_the_db_tier() -> None:
    assert re.search(r'pytest .*-m db\b', _run_text(WORKFLOW['jobs']['db']))


def test_db_job_is_gated_by_the_code_path_filter() -> None:
    job = WORKFLOW['jobs']['db']
    assert job['needs'] == 'changes'
    assert "needs.changes.outputs.code == 'true'" in job['if']


def test_every_offline_pytest_command_excludes_db() -> None:
    commands = []
    for name, job in WORKFLOW['jobs'].items():
        if name == 'db':
            continue
        for step in job.get('steps', []):
            text = ' '.join(step.get('run', '').split())
            commands += re.findall(r'pytest [^|;]*?-m \'[^\']*\'', text)
    selecting = [c for c in commands if '-m families' not in c]
    assert selecting, 'no offline pytest command found'
    for command in selecting:
        assert "-m 'not live and not families and not db and not native'" in command, command
