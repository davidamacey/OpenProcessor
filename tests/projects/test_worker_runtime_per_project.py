"""Detection worker: each item's own project's runtime/config, never a
sibling's (projects_plan.md §5.1.5/§5.1.8).

RED-FIRST evidence (pre-fix): before ``_ItemTask.project`` and the
consumer's ``set_bound_project(t.project)`` call existed, a worker
process bound exactly one project for its whole lifetime (``--project``/
``$OP_PROJECT``), so two items from different projects processed by the
same consumer resolved the SAME (whichever-was-bound-last) project's
config -- there was no per-item rebind at all. See the task report for
the captured failure text against the pre-fix code.
"""

from __future__ import annotations

import json
import socket
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.curation.worker.fairness import _liveness_path, write_liveness
from scripts.curation.worker.state import _ItemTask
from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project, set_bound_project
from src.config.projects import ProjectRecord, resources_for_new


pytestmark = pytest.mark.unbound


def read_liveness(record: ProjectRecord, *, host: str | None = None) -> dict | None:
    path = _liveness_path(record, host or socket.gethostname())
    return json.loads(path.read_text()) if path.exists() else None


def _record(tmp_path: Any, slug: str) -> ProjectRecord:
    now = datetime.now(UTC).isoformat()
    resources = resources_for_new(slug, base_curation_config())
    state_dir = tmp_path / slug
    state_dir.mkdir(parents=True, exist_ok=True)
    resources = resources.__class__(**{**resources.__dict__, 'project_state_dir': state_dir})
    return ProjectRecord(
        slug=slug,
        display_name=slug,
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources,
    )


def test_each_item_resolves_its_own_project_config(tmp_path: Any) -> None:
    alpha = _record(tmp_path, 'alpha')
    beta = _record(tmp_path, 'beta')
    # Distinct "active profile" proxy per project: mlflow_experiment and
    # project_state_dir are both real per-project resource fields
    # (PROJECT_SCOPED_FIELDS) that differ by construction for any two
    # projects -- a stand-in for a per-project detection profile, which
    # does not exist as a resource field in this codebase (grepped;
    # only a process-wide OP_REGION_PROFILE env var does).
    assert alpha.resources.mlflow_experiment != beta.resources.mlflow_experiment
    assert alpha.resources.project_state_dir != beta.resources.project_state_dir

    task_alpha = _ItemTask(
        crop_id='a-1',
        storage_key='/a.jpg',
        item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
        region_status='pending_detection',
        class_name='',
        project=alpha,
    )
    task_beta = _ItemTask(
        crop_id='b-1',
        storage_key='/b.jpg',
        item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
        region_status='pending_detection',
        class_name='',
        project=beta,
    )

    # Simulate a single consumer processing task_alpha then task_beta,
    # exactly as runner.py's stage_a_consumer/stage_a_sam_consumer do at
    # the top of their per-item loop body.
    resolved_experiments = []
    resolved_train_dirs = []
    for t in (task_alpha, task_beta):
        set_bound_project(t.project)
        bound = current_project()
        assert bound.record.slug == t.project.slug
        resolved_experiments.append(bound.record.resources.mlflow_experiment)
        resolved_train_dirs.append(bound.record.resources.project_state_dir)

    assert resolved_experiments == [
        alpha.resources.mlflow_experiment,
        beta.resources.mlflow_experiment,
    ]
    assert resolved_train_dirs == [
        alpha.resources.project_state_dir,
        beta.resources.project_state_dir,
    ]
    # Processing beta must not have left alpha's project bound.
    assert current_project().record.slug == 'beta'


def test_liveness_lands_under_each_projects_own_location_never_merged(tmp_path: Any) -> None:
    alpha = _record(tmp_path, 'alpha')
    beta = _record(tmp_path, 'beta')

    write_liveness(alpha, inflight=3, applied=True, paused=False, host='workerhost')
    write_liveness(beta, inflight=7, applied=True, paused=False, host='workerhost')

    alpha_doc = read_liveness(alpha, host='workerhost')
    beta_doc = read_liveness(beta, host='workerhost')
    assert alpha_doc is not None
    assert beta_doc is not None
    assert alpha_doc['project'] == 'alpha'
    assert alpha_doc['inflight'] == 3
    assert beta_doc['project'] == 'beta'
    assert beta_doc['inflight'] == 7

    # Each doc must live under its OWN project's state dir -- not one
    # shared file, and not visible under the other project's dir.
    alpha_path = alpha.resources.project_state_dir / 'runtime_detection_worker_workerhost.json'
    beta_path = beta.resources.project_state_dir / 'runtime_detection_worker_workerhost.json'
    assert alpha_path.exists()
    assert beta_path.exists()
    assert alpha_path != beta_path
    assert alpha_path.read_text() != beta_path.read_text()


@pytest.mark.asyncio
async def test_liveness_is_refreshed_on_a_timer_without_new_fetches(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker mid-way through a long batch (queue full, or every pending
    item already in flight) never reaches the producer's post-fetch write.
    Liveness must still refresh on its own timer, or busy.py reads the
    worker as idle after 120s and a delete/archive goes through mid-batch."""
    import asyncio

    from scripts.curation.worker import fairness

    alpha, beta = _record(tmp_path, 'alpha'), _record(tmp_path, 'beta')
    writes: list[tuple[str, int]] = []
    real_write = fairness.write_liveness

    def _recording_write(record: ProjectRecord, **kwargs: Any) -> None:
        writes.append((record.slug, kwargs['inflight']))
        real_write(record, **kwargs)

    monkeypatch.setattr(fairness, 'write_liveness', _recording_write)
    monkeypatch.setattr(fairness, 'is_project_paused', lambda _p: False)
    stop = asyncio.Event()
    clock = {'now': 0.0, 'waits': 0}

    # The loop's only waits are its poll timeouts: stand in for them with a fake clock so the
    # count of refreshes depends on the loop's logic, not on how loaded the host is.
    async def _poll_wait(_awaitable: Any, timeout: float) -> None:
        _awaitable.close()
        clock['now'] += timeout
        clock['waits'] += 1
        if clock['waits'] == 8:
            stop.set()

    monkeypatch.setattr(
        fairness, 'time', SimpleNamespace(monotonic=lambda: clock['now'], time=time.time)
    )
    monkeypatch.setattr(fairness, 'asyncio', SimpleNamespace(wait_for=_poll_wait))
    await fairness.liveness_loop(
        lambda: [alpha, beta], lambda: {'alpha': 3}, stop, interval_s=1.0, poll_s=1.0
    )

    # one write per interval tick, 8 ticks, for each project
    assert writes.count(('alpha', 3)) == 8
    assert writes.count(('beta', 0)) == 8
    doc = read_liveness(alpha)
    assert doc is not None
    assert doc['inflight'] == 3


@pytest.mark.asyncio
async def test_liveness_drops_to_idle_promptly_not_on_the_next_interval(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#249: when a project's last in-flight item lands, the busy check must see
    inflight 0 within a poll, not up to a full liveness interval later (a DELETE
    right after an ingest finished answered 409 on the stale count)."""
    import asyncio

    from scripts.curation.worker import fairness

    alpha = _record(tmp_path, 'alpha')
    monkeypatch.setattr(fairness, 'is_project_paused', lambda _p: False)
    counts = {'alpha': 3}
    stop = asyncio.Event()
    task = asyncio.create_task(
        fairness.liveness_loop(lambda: [alpha], lambda: counts, stop, interval_s=30.0, poll_s=0.01)
    )
    await asyncio.sleep(0.05)
    first = read_liveness(alpha)
    assert first is not None
    assert first['inflight'] == 3
    counts['alpha'] = 0
    await asyncio.sleep(0.1)
    doc = read_liveness(alpha)
    stop.set()
    await task
    assert doc is not None
    assert doc['inflight'] == 0
