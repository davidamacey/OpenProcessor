"""The 1,000-job load check (the job-queue plan step 24, owner decision D-83).

``VERIFY_LOAD_JOBS`` sets the job count (default 1000; use 50 for a smoke run of the same path).
It queues that many deployment-wide ``noop`` jobs, with one project-scoped ``vlm_label_batch`` job
(empty crop list) in each of 10 projects started among them, against 4 ``jobs-worker`` processes
(2 replicas, concurrency 2) and requires: every job ends ``completed``; none is lost or run twice (one ``job_attempts`` row
per job); no deadlock in the worker logs; the peak of ``pg_stat_activity`` stays inside the
connection budget (``max_connections - 13``, 02b section 8); the run ends inside the bound of
1.2 s per job (20 minutes for 1,000). The timings are printed and written to
``docker/test/verify-data/job_load_<N>.json`` (git-ignored) for the report.

Fairness (plan step 24): every project's first job must start within 60 s, so project jobs are
not starved behind the deployment flood. The flood is ``noop`` because commit 3b792af7c7 gave every
project-scoped kind on queue ``jobs`` an exclusive group (one active ``vlm_label_batch`` per
project, so a project can no longer hold 100 of them); ``noop`` is deployment-wide with none.
Heartbeat lag is recorded when a job beat before it ended (-1 otherwise).
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from tests.live import _compose
from tests.live._jobs import start_burst
from tests.live.conftest import API_PREFIX, VERIFY_DATA_DIR, create_project


if TYPE_CHECKING:
    from collections.abc import Iterator

COUNT = int(os.environ.get('VERIFY_LOAD_JOBS', '1000'))
REPLICAS = 2
PROJECTS = 10
FIRST_START_WITHIN_S = 60.0
# The flood: queue `jobs`, deployment scope, no exclusive group (a project-scoped kind admits one
# active job per project since 3b792af7c7). The per-project job is the cheapest project kind: an
# empty crop list makes the real handler return at once.
KIND = 'noop'
PROJECT_KIND = 'vlm_label_batch'
TOTAL = COUNT + PROJECTS
BOUND_S_PER_JOB = 1.2
ACTIVE = ('queued', 'running', 'cancelling')
CONNECTION_RESERVE = 13
SCALE_S = 240  # the bound of each `compose up --scale` call (fixture setup and teardown)
LOGS_S = 300  # the bound of the worker-log read
PROJECT_SETUP_S = 120  # ten projects created and a VLM endpoint activated on each
# pytest-timeout covers setup + call + teardown of the item, so the item budget is the sum of the
# bounds inside it. At the default 400 s a 224 s run was cut short inside the scale-down, which
# left the second jobs-worker replica running for every later test.
ITEM_TIMEOUT_S = int(
    SCALE_S + PROJECT_SETUP_S + max(120.0, TOTAL * BOUND_S_PER_JOB) + LOGS_S + SCALE_S
)
pytestmark = [pytest.mark.live, pytest.mark.timeout(ITEM_TIMEOUT_S)]


class _ConnectionSampler:
    """Polls the connection count of the database every 2 s for the length of the run."""

    def __init__(self) -> None:
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            out = _compose.psql(
                'SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()'
            )
            self.peak = max(self.peak, int(out))
            self._stop.wait(2.0)

    def __enter__(self) -> _ConnectionSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=30)


@pytest.fixture
def four_job_workers() -> Iterator[None]:
    """2 jobs-worker replicas at concurrency 2, put back to one afterwards."""
    _compose.compose(
        'up', '-d', '--no-deps', '--no-build', '--wait', '--scale', f'jobs-worker={REPLICAS}',
        'jobs-worker', timeout=240,
    )  # fmt: skip
    yield
    _compose.compose(
        'up', '-d', '--no-deps', '--no-build', '--wait', '--scale', 'jobs-worker=1', 'jobs-worker',
        timeout=240,
    )  # fmt: skip


def _by_status(run: str) -> dict[str, int]:
    rows = _compose.psql(
        f"SELECT status, count(*) FROM jobs WHERE params->>'load_run' = '{run}' GROUP BY 1"
    )
    return {k: int(v) for k, v in (line.split('|') for line in rows.splitlines() if line)}


def test_a_burst_of_small_jobs_all_complete_once(api: Any, four_job_workers: None) -> None:
    run = uuid.uuid4().hex
    slugs = [f'load{n}{run[:5]}' for n in range(PROJECTS)]
    for slug in slugs:
        create_project(api, slug, f'Load {slug}')
        # A project calls no VLM until it activates one; the handler fails without an endpoint.
        base = f'{API_PREFIX}/projects/{slug}/vlm/endpoints'
        active = api.get(f'{base}/active').json()['active']
        activated = api.post(
            f'{base}/env/activate',
            json={'force': True, 'acknowledge_external': True, 'expected_active': active},
        )
        assert activated.status_code == 200, activated.text
    max_connections = int(_compose.psql('SHOW max_connections'))
    with _ConnectionSampler() as sampler:
        began = time.monotonic()
        enqueue_s = start_burst(COUNT, run, slugs, KIND, PROJECT_KIND)
        bound_s = max(120.0, TOTAL * BOUND_S_PER_JOB)
        status: dict[str, int] = {}
        while time.monotonic() - began < bound_s:
            status = _by_status(run)
            if sum(status.values()) == TOTAL and not any(status.get(s) for s in ACTIVE):
                break
            time.sleep(3.0)
        total_s = time.monotonic() - began

    assert status == {'completed': TOTAL}, (
        f'after {total_s:.0f} s (bound {bound_s:.0f} s): {status}'
    )
    attempts = _compose.psql(
        'SELECT count(*), count(DISTINCT a.job_id), max(a.attempt) FROM job_attempts a '
        f"JOIN jobs j ON j.id = a.job_id WHERE j.params->>'load_run' = '{run}'"
    )
    assert attempts == f'{TOTAL}|{TOTAL}|1', f'a job ran twice or was lost: {attempts}'
    claim = _compose.psql(
        'SELECT extract(epoch FROM percentile_cont(0.5) WITHIN GROUP (ORDER BY a.started_at - j.created_at)), '
        'extract(epoch FROM max(a.started_at - j.created_at)) FROM job_attempts a '
        f"JOIN jobs j ON j.id = a.job_id WHERE j.params->>'load_run' = '{run}'"
    )
    p50, worst = (float(x) for x in claim.split('|'))
    first = _compose.psql(
        'SELECT extract(epoch FROM max(f)) FROM (SELECT min(a.started_at - j.created_at) AS f '
        'FROM job_attempts a JOIN jobs j ON j.id = a.job_id '
        f"WHERE j.params->>'load_run' = '{run}' AND j.project_id IS NOT NULL "
        'GROUP BY j.project_id) t'
    )
    worst_first = float(first)
    assert worst_first <= FIRST_START_WITHIN_S, (
        f'a project waited {worst_first:.1f} s for its first job'
    )
    beat = _compose.psql(
        'SELECT coalesce(extract(epoch FROM percentile_cont(0.5) WITHIN GROUP '
        '(ORDER BY j.heartbeat_at - a.started_at)), -1) FROM job_attempts a '
        f"JOIN jobs j ON j.id = a.job_id WHERE j.params->>'load_run' = '{run}' "
        'AND j.heartbeat_at IS NOT NULL'
    )
    logs = _compose.compose('logs', '--no-log-prefix', 'jobs-worker', timeout=300).stdout
    bad = [ln for ln in logs.splitlines() if 'deadlock' in ln.lower()]
    assert not bad, bad[:5]
    assert sampler.peak <= max_connections - CONNECTION_RESERVE, (
        f'peak {sampler.peak} connections of {max_connections}'
    )
    report: dict[str, Any] = {
        'jobs': TOTAL,
        'deployment_jobs': COUNT,
        'workers': f'{REPLICAS} replicas x concurrency 2',
        'enqueue_s': round(enqueue_s, 1),
        'total_s': round(total_s, 1),
        'jobs_per_s': round(TOTAL / total_s, 2),
        'claim_p50_s': round(p50, 2),
        'claim_max_s': round(worst, 2),
        'projects': PROJECTS,
        'kind': KIND,
        'project_kind': PROJECT_KIND,
        'worst_first_start_s': round(worst_first, 2),
        'heartbeat_after_start_p50_s': round(float(beat), 2),  # -1: no job beat before it ended
        'peak_connections': sampler.peak,
        'max_connections': max_connections,
    }
    (VERIFY_DATA_DIR / f'job_load_{COUNT}.json').write_text(json.dumps(report, indent=2))
    print(f'JOB_LOAD {json.dumps(report)}')
