"""Delivery on every queue the main compose routes (audit: queue delivery was MISSING).

One job per queue, started through the job service, must be claimed and finished by the worker that
consumes that queue and by no other. ``job_attempts.owner`` is ``<container hostname>:<pid>`` of the
claiming worker, so the check compares it with the hostname of the expected service. The beat tick
queues (``periodic``, ``arbiter``) have no job row: a task sent to the queue must be reported
``succeeded`` in the log of its consumer.

Needs the live harness with every consumer of ``docker/test/compose.yml`` up::

    docker compose -p op-live-a -f docker/test/compose.yml up -d --wait
    .venv/bin/python -m pytest tests/live/test_queue_delivery.py -v --no-cov -m live
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.config.job_kinds import KINDS
from src.config.queue import NON_JOB_QUEUES, TaskQueues
from tests.live import _compose
from tests.live._ingest_support import ingest_project, picture
from tests.live._jobs import send_task, start_job_in_project
from tests.live.conftest import wait_job, wait_until


pytestmark = pytest.mark.live

TERMINAL = {'completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'}

# queue -> (compose service that consumes it, the job kind to start on it, its params)
JOB_QUEUES: dict[str, tuple[str, str, dict[str, Any]]] = {
    TaskQueues.JOBS: ('jobs-worker', 'noop', {}),
    TaskQueues.OPEN_VOCAB: ('open-vocab-worker', 'open_vocab_drain', {}),
    TaskQueues.AUTOLABEL: ('autolabel-worker', 'autolabel', {}),
    TaskQueues.GPU_EVAL: ('eval-worker', 'bakeoff', {}),
    TaskQueues.GPU_PROBE: ('probe-worker', 'probe', {}),
    # Real handlers: a media pass over a project with no folder source, and a phone drain with no upload
    # due, each finish at once with nothing to do.
    TaskQueues.LIBRARY_SCAN: ('library-scan-worker', 'library_metadata_scan', {}),
    TaskQueues.PHONE_INGEST: ('phone-ingest-worker', 'phone_upload_process', {}),
}
# The queues whose job above runs its real handler, so its result does not name the queue.
REAL_HANDLER_QUEUES = frozenset({TaskQueues.JOBS, TaskQueues.LIBRARY_SCAN, TaskQueues.PHONE_INGEST})
# These need real inputs (a cluster run, a training set, an assist-loop project, a backup place, an
# uploaded checkpoint); a job on each is claimed and finished by its consumer in test_live_clusters.py,
# test_live_train.py, test_live_assist_loop.py, test_live_restore.py (it makes the backup place and a
# backup itself; backup-worker is the backup queue's one consumer) and test_live_models_promote.py
# (export-worker runs the product's model_export handler, which converts real weights).
PROVED_ELSEWHERE = (
    TaskQueues.ASSIST_LOOP,
    TaskQueues.CLUSTER,
    TaskQueues.GPU_TRAIN,
    TaskQueues.BACKUP,
    TaskQueues.GPU_EXPORT,
)
# The library queue has no job kind of its own yet: each library lane that routes a task module to
# TaskQueues.LIBRARY proves its job is claimed by library-worker in its own live test.
# The media queues are consumed by media-remux-worker, media-transcode-worker, media-analyse-worker and
# library-render-worker; their jobs arrive with the video and render lanes, which prove them in
# their own live tests.
PROVED_LATER = (
    TaskQueues.LIBRARY,
    TaskQueues.MEDIA_REMUX,
    TaskQueues.MEDIA_TRANSCODE,
    TaskQueues.MEDIA_RENDER,
    TaskQueues.MEDIA_ANALYSE,
)
# The interactive queue carries label_op and label_undo, which need items and a class, so the case
# is a real labeling write (test_a_label_write_and_its_undo_run_on_the_interactive_worker below).
PROVED_HERE_WITH_DATA = (TaskQueues.INTERACTIVE,)
TICK_QUEUES: dict[str, tuple[str, str]] = {
    TaskQueues.PERIODIC: ('periodic-worker', 'op.periodic.job_stats'),
    TaskQueues.ARBITER: ('arbiter-worker', 'op.periodic.gpu_arbiter'),
}


def test_every_queue_is_covered_by_this_file_or_a_named_one() -> None:
    assert (
        set(JOB_QUEUES)
        | set(TICK_QUEUES)
        | set(PROVED_ELSEWHERE)
        | set(PROVED_HERE_WITH_DATA)
        | set(PROVED_LATER)
    ) == set(TaskQueues.ALL)
    assert set(TICK_QUEUES) == NON_JOB_QUEUES


@pytest.mark.parametrize('queue', sorted(JOB_QUEUES))
def test_a_job_on_each_queue_is_claimed_and_finished_by_its_own_worker(queue: str) -> None:
    service, kind, params = JOB_QUEUES[queue]
    assert KINDS[kind].queue == queue
    job_id = start_job_in_project(kind, **params)
    # Project jobs are not in the deployment-wide GET /jobs, so the row is read from the database.
    row = wait_until(
        lambda: (
            _compose.psql(f"SELECT status FROM jobs WHERE id = '{job_id}'") in TERMINAL
            and _compose.psql(
                f"SELECT status, attempt, coalesce(result->>'queue', '') FROM jobs WHERE id = '{job_id}'"
            )
        ),
        timeout=90,
        interval=1.0,
    )
    assert row, f'job {job_id} did not finish on queue {queue}'
    status, attempt, result_queue = row.split('|')
    assert (status, attempt) == ('completed', '1'), row
    owners = _compose.psql(f"SELECT owner FROM job_attempts WHERE job_id = '{job_id}'")
    assert owners.split(':')[0] in _compose.service_hostnames(service), (
        f'queue {queue}: claimed by {owners}, expected a {service} container'
    )
    if queue not in REAL_HANDLER_QUEUES:
        assert result_queue == queue  # the fake handler of that queue ran it


@pytest.mark.parametrize('queue', sorted(TICK_QUEUES))
def test_a_tick_sent_to_each_beat_queue_runs_on_its_consumer(queue: str) -> None:
    service, task = TICK_QUEUES[queue]
    task_id = str(uuid.uuid4())
    send_task(task, task_id)
    needle = f'{task}[{task_id}] succeeded'
    seen = wait_until(
        lambda: needle in _compose.compose('logs', '--no-log-prefix', service).stdout,
        timeout=60,
        interval=1.0,
    )
    assert seen, f'{service} never reported {needle!r}'
    others = [s for q, (s, _) in TICK_QUEUES.items() if q != queue]
    for other in others:
        assert task_id not in _compose.compose('logs', '--no-log-prefix', other).stdout


def test_a_label_write_and_its_undo_run_on_the_interactive_worker(api: Any) -> None:
    """``label_op`` and ``label_undo`` are routed to ``interactive``: a real bulk label, then its
    undo, each claimed by an ``interactive-worker`` container and by no other."""
    assert KINDS['label_op'].queue == TaskQueues.INTERACTIVE
    assert KINDS['label_undo'].queue == TaskQueues.INTERACTIVE
    with ingest_project(api, 'qdeliv') as project:
        resp = api.post(
            f'{project.prefix}/ingest/upload',
            files=[('images', ('q.jpg', picture((10, 120, 200)), 'image/jpeg'))],
        )
        assert resp.status_code == 200, resp.text
        listed = api.get(f'{project.prefix}/crops', params={'limit': 1})
        assert listed.status_code == 200, listed.text
        crops = listed.json()['crops']
        assert crops, 'the upload stored no item'
        crop_id = crops[0]['id']
        class_id = api.get(f'{project.prefix}/classes').json()['classes'][0]['class_id']

        labeled = api.put(
            f'{project.prefix}/crops/batch_label',
            json={'crop_ids': [crop_id], 'class_id': class_id},
        )
        assert labeled.status_code == 202, labeled.text
        jobs = {'label_op': labeled.json()['job_id']}
        assert wait_job(api, jobs['label_op'], prefix=project.prefix)['status'] == 'completed'
        undone = api.post(
            f'{project.prefix}/label_ops/{labeled.json()["op_id"]}/undo', json={'dry_run': False}
        )
        assert undone.status_code == 202, undone.text
        jobs['label_undo'] = undone.json()['job_id']
        assert wait_job(api, jobs['label_undo'], prefix=project.prefix)['status'] == 'completed'

        expected = _compose.service_hostnames('interactive-worker')
        for kind, job_id in jobs.items():
            owners = _compose.psql(f"SELECT owner FROM job_attempts WHERE job_id = '{job_id}'")
            assert owners.split(':')[0] in expected, (
                f'{kind} {job_id} claimed by {owners}, expected an interactive-worker container'
            )
