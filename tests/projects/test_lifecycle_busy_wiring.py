"""P3F item 1/3: delete/archive's busy check runs through
``src.services.projects.busy.running_jobs`` (the §5.4 job inventory),
not a bespoke file scan, and the 409 ``project_busy`` body carries typed
``JobRef`` objects (Cropwright rev-3 delta 11), not raw ids.
"""

from __future__ import annotations

import asyncio

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.projects import delete as delete_mod, lifecycle, lifecycle_checks
from src.services.projects.registry import ProjectRegistry, set_project_registry

from .conftest import seed_default_project


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('projects_state_env', 'pg_registry')]


def test_running_jobs_delegates_to_busy_module() -> None:
    """lifecycle_checks.running_jobs must call busy.running_jobs, not re-scan
    job dirs itself -- proven by faking busy.running_jobs and asserting
    its fake JobRef surfaces through."""
    from src.services.projects import busy

    async def _run() -> None:
        # P3F item 3 (B2(a) residual): create_project's registry
        # refresh_strict() needs a real, reachable registry bound during
        # the create itself -- set it before create_project runs.
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        record, _ = await lifecycle.create_project(slug='cars', display_name='Cars')

        calls = []

        def _fake_running_jobs(rec):
            calls.append(rec.slug)
            return [busy.JobRef(kind='train', job_id='fake-job-1')]

        real = busy.running_jobs
        busy.running_jobs = _fake_running_jobs
        try:
            jobs = await lifecycle_checks.running_jobs(record)
        finally:
            busy.running_jobs = real

        assert calls == ['cars']
        assert len(jobs) == 1
        assert jobs[0].kind == 'train'
        assert jobs[0].id == 'fake-job-1'

    asyncio.run(_run())


def test_archive_busy_409_carries_typed_job_refs(monkeypatch) -> None:
    from src.services.projects import busy

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        record, _ = await lifecycle.create_project(slug='cars', display_name='Cars')

        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [busy.JobRef(kind='bakeoff', job_id='run-42')],
        )

        with pytest.raises(RequestRejectedError) as exc_info:
            await lifecycle.archive_project(slug='cars', expected_revision=record.revision)

        detail = exc_info.value.detail
        assert detail['error'] == 'project_busy'
        assert detail['jobs'] == [
            {
                'kind': 'bakeoff',
                'kind_label': 'Bake-off',
                'id': 'run-42',
                'label': 'run-42',
                'started_at': None,
            }
        ]

    asyncio.run(_run())


def test_running_jobs_uses_the_real_label_when_the_source_provides_one(monkeypatch) -> None:
    """P3F pass-3 m-b: lifecycle_checks.running_jobs must use busy.JobRef.label
    when the source set a real one, falling back to job_id ONLY when it
    didn't (test_delete_busy_409_carries_typed_job_refs below covers the
    fallback case with no label set)."""
    from src.services.projects import busy

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        record, _ = await lifecycle.create_project(slug='cars', display_name='Cars')

        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [busy.JobRef(kind='train', job_id='run-7', label='Nightly YOLO run')],
        )

        jobs = await lifecycle_checks.running_jobs(record)
        assert jobs[0].id == 'run-7'
        assert jobs[0].label == 'Nightly YOLO run'

    asyncio.run(_run())


def test_delete_busy_409_carries_typed_job_refs(monkeypatch) -> None:
    from src.services.projects import busy

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        _record, _ = await lifecycle.create_project(slug='cars', display_name='Cars')
        await lifecycle.create_project(slug='dogs', display_name='Dogs')

        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [busy.JobRef(kind='train', job_id='run-7')],
        )

        with pytest.raises(RequestRejectedError) as exc_info:
            await delete_mod.delete_project(slug='cars', confirm='cars')

        detail = exc_info.value.detail
        assert detail['error'] == 'project_busy'
        assert detail['jobs'] == [
            {
                'kind': 'train',
                'kind_label': 'Training run',
                'id': 'run-7',
                'label': 'run-7',
                'started_at': None,
            }
        ]

    asyncio.run(_run())


def test_delete_with_force_starts_past_running_jobs_and_leaves_the_cancel_to_the_drain(
    monkeypatch,
) -> None:
    """``force`` no longer answers 409 ``project_busy`` for running jobs: the delete flips to
    ``deleting`` and the finish cancels them through the job system (``_wait_for_drain``)."""
    from src.services.projects import busy

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await lifecycle.create_project(slug='cars', display_name='Cars')
        await lifecycle.create_project(slug='dogs', display_name='Dogs')
        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [busy.JobRef(kind='vlm_label_batch', job_id='job-1')],
        )
        with pytest.raises(RequestRejectedError) as refused:
            await delete_mod.delete_project(slug='cars', confirm='cars')
        assert refused.value.detail['error'] == 'project_busy'

        record = await delete_mod.delete_project(slug='cars', confirm='cars', force=True)
        assert record.status == 'deleting'

    asyncio.run(_run())


def test_busy_message_names_the_jobs_and_hints_at_the_worker_settle(monkeypatch) -> None:
    """#249: a 409 right after an ingest says which job is busy, and that a
    detection worker's in-flight batch clears on its own within seconds."""
    from src.services.projects import busy

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        record, _ = await lifecycle.create_project(slug='cars', display_name='Cars')
        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [busy.JobRef(kind='detection_worker', job_id='host-a')],
        )
        with pytest.raises(RequestRejectedError) as exc_info:
            await lifecycle.archive_project(slug='cars', expected_revision=record.revision)
        message = exc_info.value.detail['message']
        assert 'detection_worker' in message or 'Detection worker' in message
        assert 'host-a' in message
        assert 'retry' in message

    asyncio.run(_run())


def test_a_maintenance_job_does_not_refuse_an_archive(monkeypatch) -> None:
    """A periodic summary compaction starts on its own and rewrites no item, class or box."""
    from src.services.projects import busy

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        record, _ = await lifecycle.create_project(slug='cars', display_name='Cars')
        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [busy.JobRef(kind='sum_compact', job_id='job-1')],
        )
        archived = await lifecycle.archive_project(slug='cars', expected_revision=record.revision)
        assert archived.status == 'archived'
        assert [j.kind for j in await lifecycle_checks.running_jobs(record)] == ['sum_compact']
        monkeypatch.setattr(
            busy,
            'running_jobs',
            lambda _rec: [
                busy.JobRef(kind='sum_compact', job_id='job-1'),
                busy.JobRef(kind='train', job_id='run-7'),
            ],
        )
        assert [j.kind for j in await lifecycle_checks.blocking_jobs(record)] == ['train']

    asyncio.run(_run())
