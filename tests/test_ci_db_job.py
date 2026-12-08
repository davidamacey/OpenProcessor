"""The CI ``db`` job: the product's Postgres image, ``-m db``, code changes only; and no offline
pytest command of the workflow runs the ``db`` tier.

GitHub Actions service containers pull a published image
(https://docs.github.com/en/actions/using-containerized-services/about-service-containers), so the job
builds the image instead and the test fixture starts it.
"""

from __future__ import annotations

import re
import sys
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


def _pytest_command(job: dict) -> str:
    return next(
        ' '.join(step['run'].replace('\\\n', ' ').split())
        for step in job['steps']
        if re.search(r'pytest .*-m db\b', step.get('run', ''))
    )


def test_db_job_is_sharded_and_every_shard_reports_its_own_coverage_file() -> None:
    """One runner could not run the whole tier in its time limit (6,100 tests), so the job is a matrix
    like the offline suite: the number of groups equals ``--splits``, the group comes from the matrix,
    and each shard's coverage file and artifact have a name of their own (the coverage job combines
    ``.coverage.shard*``, and artifacts of one name collide)."""
    job = WORKFLOW['jobs']['db']
    groups = job['strategy']['matrix']['group']
    command = _pytest_command(job)
    assert f'--splits {len(groups)} ' in command
    assert '--group ${{ matrix.group }}' in command
    assert job['strategy']['fail-fast'] is False
    assert job['env']['COVERAGE_FILE'] == '.coverage.shard-db${{ matrix.group }}'
    upload = next(
        s for s in job['steps'] if s.get('uses', '').startswith('actions/upload-artifact')
    )
    assert upload['with']['name'] == 'coverage-shard-db${{ matrix.group }}'
    assert upload['with']['path'] == job['env']['COVERAGE_FILE']


def test_db_job_runs_at_most_two_workers_and_samples_the_runner_resources() -> None:
    """Each worker owns a PostgreSQL whose data is in RAM (3 to 4 GB at the big seeded modules), so the
    16 GB runner takes two, and the sampler leaves memory readings in the log of a runner that is
    shut down (which runs no later step)."""
    job = WORKFLOW['jobs']['db']
    command = _pytest_command(job)
    assert re.search(r'-n 2\b', command)
    run = next(s['run'] for s in job['steps'] if 'ci_resource_sampler.sh' in s.get('run', ''))
    assert (ROOT / 'scripts' / 'dev' / 'ci_resource_sampler.sh').is_file()
    assert any(s.get('if') == 'failure()' and 'free -m' in s['run'] for s in job['steps'])
    assert run.index('ci_resource_sampler.sh') < run.index('pytest')


def test_the_test_postgres_keeps_its_wal_small_because_its_data_directory_is_ram() -> None:
    """``max_wal_size`` was 8 GB: two servers held 9.3 and 5.9 GB for three plan files and a 16 GB runner
    was shut down. The cap is a size, not a switch; it stays at or under 2 GB."""
    sys.path.insert(0, str(ROOT / 'tests'))
    from fixtures.postgres import SERVER_COMMAND

    setting = next(c for c in SERVER_COMMAND if c.startswith('max_wal_size='))
    size = setting.split('=', 1)[1]
    assert size.endswith(('MB', 'GB'))
    megabytes = int(size[:-2]) * (1024 if size.endswith('GB') else 1)
    assert megabytes <= 2048
