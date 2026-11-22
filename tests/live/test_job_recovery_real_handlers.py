"""Job recovery with REAL handlers (audit: recovery was only proven with the noop jobs).

Every check holds a real handler mid-run by freezing the one service it is waiting on
(``docker compose pause``: the cgroup freezer, so connections hang instead of failing), then hurts
the worker or the API and asserts on the ``jobs`` / ``job_attempts`` rows and on the side effects in
the record:

* ``class_merge`` (real handler, re-fold of the items, not auto-resume) held on a table lock of the
  record: a session of the test locks ``item_state`` against writes, so the handler's first chunk
  waits on it (PostgreSQL docs, explicit locking, ``SHARE ROW EXCLUSIVE``);
* ``vlm_label_batch`` (real handler, VLM calls) held on the fake VLM.

Policy under test (02b section 4): a lease that expires moves ``running`` to ``interrupted``
(reaper rule a); an ``interrupted`` job of an auto-resume kind is requeued (rule b) and finished by
the next claim; any other kind stays ``interrupted`` and a stale message does not run it again; a
cancelled queued job is never claimed. Docs: https://docs.docker.com/reference/cli/docker/compose/pause/
"""

from __future__ import annotations

import contextlib
import subprocess  # nosec B404 - holds one session of the harness's own postgres
import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from tests.live import _compose
from tests.live._heal import heal_stack
from tests.live._jobs import cancel_job_in_container
from tests.live._record import cohort_crop_ids, item_doc
from tests.live.conftest import (
    COMPOSE_FILE_ARGS,
    COMPOSE_PROJECT,
    JOB_TERMINAL,
    REPO_ROOT,
    wait_until,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.live

# Match docker/test/compose.yml: OP_JOB_LEASE_TTL_S=40 plus one reaper tick (OP_REAPER_INTERVAL_S=10) and slack.
INTERRUPT_WITHIN_S = 80
REAPER_TICK_S = 10


def _job(api_client: Any, job_id: str) -> dict[str, Any]:
    resp = api_client.get(f'/jobs/{job_id}')
    assert resp.status_code == 200, resp.text
    job: dict[str, Any] = resp.json()
    return job


def _status(api_client: Any, job_id: str) -> str:
    return str(_job(api_client, job_id)['status'])


def _wait_status(
    api_client: Any, job_id: str, wanted: set[str], timeout_s: float
) -> dict[str, Any]:
    wait_until(lambda: _status(api_client, job_id) in wanted, timeout=timeout_s, interval=2.0)
    return _job(api_client, job_id)


def _attempts(job_id: str) -> list[tuple[str, str]]:
    """``(owner, outcome)`` per attempt, oldest first."""
    rows = _compose.psql(
        f"SELECT owner, coalesce(outcome, '') FROM job_attempts WHERE job_id = '{job_id}' "
        'ORDER BY attempt'
    )
    return [tuple(line.split('|'))[:2] for line in rows.splitlines() if line]  # type: ignore[misc]


@pytest.fixture
def worker_stack() -> Iterator[None]:
    """Healthy before and after: every service this file hurts is running and unfrozen."""

    def heal() -> None:
        heal_stack(unpause=('fake-vlm', 'jobs-worker'))
        assert wait_until(
            lambda: (
                _compose.psql(
                    "SELECT count(*) FROM jobs WHERE status IN ('queued', 'running', 'cancelling')"
                )
                == '0'
            ),
            timeout=120,
            interval=3.0,
        ), 'jobs from an earlier check are still active'

    heal()
    yield
    heal()


def _crops(api_client: Any, count: int) -> list[str]:
    """Unlabelled-by-a-person, non-holdout noise crops (each check takes its own)."""
    found: list[str] = []
    for crop_id in reversed(cohort_crop_ids('noise', 80)):
        doc = item_doc(api_client, crop_id)
        if not doc['class_validated'] and not doc['test_holdout']:
            found.append(crop_id)
        if len(found) == count:
            return found
    raise AssertionError('the harness has too few unlabelled noise crops left')


@pytest.fixture
def merge_pair(api_client: Any) -> dict[str, Any]:
    """Two new classes and three crops a person labelled into the source class."""
    names = [f'recov_{kind}_{uuid.uuid4().hex[:6]}' for kind in ('src', 'dst')]
    ids = []
    for name in names:
        created = api_client.post('/classes', json={'name': name, 'group': 'harness'})
        assert created.status_code == 201, created.text
        ids.append(created.json()['class_id'])
    crops = _crops(api_client, 3)
    for crop in crops:
        put = api_client.put(f'/crops/{crop}/label', json={'class_id': ids[0]})
        assert put.status_code == 200, put.text
    return {'source': ids[0], 'target': ids[1], 'names': names, 'crops': crops}


_HOLD_MARK = 'pg_sleep(900)'


def _release_item_state_lock() -> None:
    _compose.psql(
        'SELECT pg_terminate_backend(pid) FROM pg_stat_activity '
        f"WHERE query LIKE '%{_HOLD_MARK}%' AND pid <> pg_backend_pid()"
    )


@contextlib.contextmanager
def _item_state_writes_held() -> Iterator[None]:
    """A session of the test holds ``item_state`` against writes; leaving the block ends it.

    The merge handler re-folds the items of the source class, so its first chunk waits on the lock
    with the job ``running`` (the registry row already points at the target).
    """
    holder = subprocess.Popen(  # nosec B603 B607 - fixed argv, one psql of the harness project
        [
            'docker', 'compose', '-p', COMPOSE_PROJECT, *COMPOSE_FILE_ARGS,
            'exec', '-T', 'postgres', 'psql', '-U', _compose.PG_USER, '-d', _compose.PG_DB, '-c',
            f'BEGIN; LOCK TABLE item_state IN SHARE ROW EXCLUSIVE MODE; SELECT {_HOLD_MARK};',
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        held = wait_until(
            lambda: (
                _compose.psql(
                    'SELECT count(*) FROM pg_locks l JOIN pg_stat_activity a USING (pid) '
                    f"WHERE a.query LIKE '%{_HOLD_MARK}%' AND l.granted AND l.mode = 'ShareRowExclusiveLock'"
                )
                not in ('', '0')
            ),
            timeout=30,
            interval=0.5,
        )
        assert held, 'the lock on item_state was not taken'
        yield
    finally:
        _release_item_state_lock()
        with contextlib.suppress(subprocess.TimeoutExpired):
            holder.wait(timeout=30)
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=30)


def _queue_merge_while_the_worker_is_frozen(api_client: Any, pair: dict[str, Any]) -> str:
    """Freeze the (booted) worker so the job waits in the queue, then queue a merge."""
    _compose.compose('pause', 'jobs-worker')
    resp = api_client.post(
        '/classes/merge', json={'source_id': pair['source'], 'target_id': pair['target']}
    )
    assert resp.status_code == 202, resp.text
    job_id = str(resp.json()['id'])
    assert _status(api_client, job_id) == 'queued'
    return job_id


def _run_held(api_client: Any, job_id: str) -> None:
    """Thaw the worker and return once the job is running (and stuck on the held lock)."""
    _compose.compose('unpause', 'jobs-worker')
    job = _wait_status(api_client, job_id, {'running'}, 120)
    assert job['status'] == 'running', job


def test_sigkill_mid_class_merge_marks_it_interrupted_and_a_retry_finishes(
    api_client: Any, merge_pair: dict[str, Any], worker_stack: None
) -> None:
    job_id = _queue_merge_while_the_worker_is_frozen(api_client, merge_pair)
    with _item_state_writes_held():
        _run_held(api_client, job_id)
        _compose.kill('jobs-worker')
        killed_at = time.monotonic()

    job = _wait_status(api_client, job_id, set(JOB_TERMINAL), INTERRUPT_WITHIN_S)
    waited = time.monotonic() - killed_at
    assert job['status'] == 'interrupted', f'after {waited:.0f} s: {job}'
    assert [outcome for _, outcome in _attempts(job_id)] == ['lost']

    _compose.up('jobs-worker')  # the stale message may be redelivered: it must not run the job
    time.sleep(REAPER_TICK_S * 2)
    again = _job(api_client, job_id)
    assert again['status'] == 'interrupted', again
    assert len(_attempts(job_id)) == 1
    for crop in merge_pair['crops']:
        assert item_doc(api_client, crop)['class_id'] == merge_pair['source'], (
            'an interrupted merge must not leave a partly relabelled item behind'
        )

    retry = api_client.post(
        '/classes/merge',
        json={'source_id': merge_pair['source'], 'target_id': merge_pair['target']},
    )
    assert retry.status_code == 202, retry.text
    done = _wait_status(api_client, str(retry.json()['id']), set(JOB_TERMINAL), 120)
    assert done['status'] == 'completed', done
    for crop in merge_pair['crops']:
        assert item_doc(api_client, crop)['class_id'] == merge_pair['target']


def test_cancelling_a_queued_job_means_it_never_runs(
    api_client: Any, merge_pair: dict[str, Any], worker_stack: None
) -> None:
    job_id = _queue_merge_while_the_worker_is_frozen(api_client, merge_pair)
    cancelled = cancel_job_in_container(job_id)
    assert cancelled['status'] == 'cancelled'

    _compose.compose(
        'unpause', 'jobs-worker'
    )  # the message is still in the queue: the claim must refuse it
    time.sleep(REAPER_TICK_S)
    job = _job(api_client, job_id)
    assert job['status'] == 'cancelled', job
    assert _attempts(job_id) == []
    for crop in merge_pair['crops']:
        assert item_doc(api_client, crop)['class_id'] == merge_pair['source']
    state = api_client.get('/classes').json()['classes']
    source = next(c for c in state if c['class_id'] == merge_pair['source'])
    assert not source.get('deprecated')


def test_an_api_restart_mid_job_leaves_the_job_running_and_readable(
    api_client: Any, worker_stack: None
) -> None:
    crops = _crops(api_client, 2)
    _compose.compose('pause', 'fake-vlm')
    resp = api_client.post('/vlm/label_batch', json={'crop_ids': crops})
    assert resp.status_code == 202, resp.text
    job_id = str(resp.json()['job_id'])
    job = _wait_status(api_client, job_id, {'running'}, 120)
    assert job['status'] == 'running', job

    _compose.compose('restart', 'api', timeout=240)
    _compose.up('api')
    during = _job(api_client, job_id)
    assert during['status'] == 'running', during
    assert during['attempt'] == 1

    _compose.compose('unpause', 'fake-vlm')
    done = _wait_status(api_client, job_id, set(JOB_TERMINAL), 180)
    assert done['status'] == 'completed', done
    assert len(_attempts(job_id)) == 1
    for crop in crops:
        assert item_doc(api_client, crop)['class_source'] == 'vlm'
