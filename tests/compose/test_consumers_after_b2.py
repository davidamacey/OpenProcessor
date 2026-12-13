"""Every Celery queue has exactly the consumer service of 02b section 7.3, and no service mounts /jobs.

Docs: https://docs.celeryq.dev/en/stable/reference/cli.html#celery-worker (``-Q``),
https://docs.docker.com/reference/compose-file/services/ (``command``, ``volumes``).
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _services
from src.config.queue import TaskQueues


# 02b section 7.3. The arbiter queue is consumed only in the render that includes the
# GPU-arbiter overlay (RC-3), so it is checked in test_arbiter_overlay.
EXPECTED = {
    TaskQueues.JOBS: 'jobs-worker',
    TaskQueues.INTERACTIVE: 'interactive-worker',
    TaskQueues.PERIODIC: 'periodic-worker',
    TaskQueues.OPEN_VOCAB: 'open-vocab-worker',
    TaskQueues.AUTOLABEL: 'curation-auto-label-worker',
    TaskQueues.ASSIST_LOOP: 'curation-assist-loop-worker',
    TaskQueues.CLUSTER: 'cluster-worker',
    TaskQueues.LIBRARY: 'library-worker',
    TaskQueues.LIBRARY_SCAN: 'library-scan-worker',
    TaskQueues.PHONE_INGEST: 'phone-ingest-worker',
    TaskQueues.MEDIA_REMUX: 'media-remux-worker',
    TaskQueues.MEDIA_TRANSCODE: 'media-transcode-worker',
    TaskQueues.MEDIA_RENDER: 'library-render',
    TaskQueues.BACKUP: 'backup-worker',
    TaskQueues.MEDIA_ANALYSE: 'media-analyse-worker',
    TaskQueues.GPU_TRAIN: 'curation-trainer',
    TaskQueues.GPU_EXPORT: 'model-export-worker',
    TaskQueues.GPU_EVAL: 'curation-evaluator',
    TaskQueues.GPU_PROBE: 'curation-probe-worker',
}
# Images whose Celery worker starts from the image ENTRYPOINT instead of a compose command.
ENTRYPOINT_FILES = {
    'curation-trainer': 'Dockerfile',
}
# The stage of the file whose ENTRYPOINT a service starts from (the root Dockerfile has several).
ENTRYPOINT_STAGES = {'curation-trainer': 'trainer'}


def _queues(name: str, service: dict[str, Any]) -> set[str]:
    command = service.get('command') or ''
    text = command if isinstance(command, str) else ' '.join(str(c) for c in command)
    if 'celery' not in text and name in ENTRYPOINT_FILES:
        dockerfile = (REPO_ROOT / ENTRYPOINT_FILES[name]).read_text()
        if name in ENTRYPOINT_STAGES:
            dockerfile = next(
                b
                for b in re.split(r'^FROM ', dockerfile, flags=re.M)
                if re.match(rf'\S+ AS {ENTRYPOINT_STAGES[name]}\n', b)
            )
        text = ' '.join(
            re.findall(r'ENTRYPOINT \[(.*?)\]', dockerfile)[-1].replace('"', '').split(',')
        )
    if ' worker ' not in f' {text} ':
        return set()
    match = re.search(r'(?:-Q|--queues)[= ]\s*([\w,]+)', text)
    return set(match.group(1).split(',')) if match else set()


def consumers(services: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, service in services.items():
        for queue in _queues(name, service):
            out.setdefault(queue, set()).add(name)
    return out


def test_each_queue_has_exactly_its_section_7_3_service() -> None:
    found = consumers(_services())
    assert {q: sorted(found.get(q, ())) for q in EXPECTED} == {
        q: [svc] for q, svc in EXPECTED.items()
    }
    assert set(found) <= set(TaskQueues.ALL)


def test_no_service_mounts_the_jobs_volume() -> None:
    mounted = [
        name
        for name, service in _services().items()
        for volume in service.get('volumes') or []
        if str(volume).split(':')[1:2] == ['/jobs'] or str(volume).startswith('openprocessor-jobs')
    ]
    assert not mounted, mounted


@pytest.mark.parametrize(
    'name', ['curation-auto-label-worker', 'curation-assist-loop-worker', 'model-export-worker']
)
def test_celery_consumers_stop_gracefully_and_remap_sigterm(name: str) -> None:
    service = _services()[name]
    env = service['environment']
    assert 'REMAP_SIGTERM=SIGQUIT' in env
    assert int(re.sub(r'\D', '', service['stop_grace_period'].split(':-')[-1])) > 30
    assert 'healthcheck' in service


def test_cluster_refresh_daemon_service_is_gone() -> None:
    assert 'curation-cluster-refresh' not in _services()


def test_the_jobs_worker_reaches_the_api_for_bulk_ingest() -> None:
    assert 'OP_API_LOOPBACK_URL=http://api:8000' in _services()['jobs-worker']['environment']
