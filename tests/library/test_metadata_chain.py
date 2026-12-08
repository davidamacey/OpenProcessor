"""The ``library_metadata_scan`` job starts after a library's photo run and on the source-scan tick.

Offline: the job queue is a recorder, the project is bound by the ``bound_library`` fixture, the run
of ``bulk_ingest_run`` is a stub that returns a result. The job path with a database is the gate's.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.library import identity_text_job, stack_chain
from src.services.library.meanings import chain as meanings_chain
from src.services.library.metadata import chain, face_regions, motion_photos
from src.services.library.people import chain as people_chain


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord

PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
FOLDER = IngestSource(
    name='photos', backend='folder', path='/x', source_id='44444444-4444-4444-8444-444444444444'
)
BUCKET = IngestSource(name='bucket', backend='s3')


@pytest.fixture(autouse=True)
def _other_follow_ups_start_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The jobs that also follow a photo run (face names, motion photos, plate reading) have their own tests."""

    async def nothing(*_a: Any) -> bool:
        return False

    monkeypatch.setattr(face_regions, 'start_after_run', nothing)
    monkeypatch.setattr(motion_photos, 'start_after_run', nothing)
    monkeypatch.setattr(identity_text_job, 'start_after_run', nothing)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    async def start(project_id: Any, kind: str, key: str, **kwargs: Any) -> bool:
        calls.append((project_id, kind, key, kwargs))
        return True

    monkeypatch.setattr(chain, 'start_job_or_busy', start)
    return calls


def _sources(monkeypatch: pytest.MonkeyPatch, *found: IngestSource) -> None:
    async def listed() -> list[IngestSource]:
        return list(found)

    monkeypatch.setattr(chain, 'list_sources', listed)


@pytest.mark.asyncio
async def test_a_library_run_starts_one_scan_keyed_by_the_run_with_the_run_as_parent(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _sources(monkeypatch, FOLDER)

    assert await chain.start_after_run(PROJECT, RUN)

    assert started == [
        (
            PROJECT,
            'library_metadata_scan',
            f'library_metadata_scan:run:{RUN}',
            {'requested_by': chain.REQUESTER, 'parent_job_id': RUN},
        )
    ]


@pytest.mark.asyncio
async def test_no_folder_source_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _sources(monkeypatch)
    assert not await chain.start_after_run(PROJECT, RUN)
    _sources(monkeypatch, BUCKET)
    assert not await chain.start_after_run(PROJECT, RUN), 'an object store has no folder to walk'
    assert started == []


@pytest.mark.asyncio
async def test_a_workspace_project_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, workspace_record: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    from src.config.project_context import bind_project

    _sources(monkeypatch, FOLDER)
    with bind_project(workspace_record):
        assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_a_busy_scan_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord
) -> None:
    async def busy(*_a: Any, **_k: Any) -> bool:
        return False

    monkeypatch.setattr(chain, 'start_job_or_busy', busy)
    _sources(monkeypatch, FOLDER)
    assert not await chain.start_after_run(PROJECT, RUN)


@pytest.mark.asyncio
async def test_the_tick_keys_the_scan_by_the_slot(started: list[tuple[Any, ...]]) -> None:
    assert await chain.start_on_tick(PROJECT, 'memories', 7)
    assert started == [(PROJECT, 'library_metadata_scan', 'library_metadata_scan:memories:7', {})]


# --- the bulk run's own handler starts the chain ------------------------------------------------


class _Run:
    result: dict[str, Any] = {'failed': 0, 'unreadable': 0, 'unaccounted': 0, 'cancelled': False}

    def __init__(self, **_: Any) -> None:
        pass

    async def run(self) -> dict[str, Any]:
        return dict(self.result)


@pytest.fixture
def handler(monkeypatch: pytest.MonkeyPatch, library_record: ProjectRecord) -> Any:
    """``bulk_ingest_run`` with the source, the queue, the sender and the run stubbed; the project is
    bound as the worker binds it."""
    from src.config.project_context import bind_project
    from src.tasks import jobs_c

    async def bound(_ctx: Any) -> Any:
        return bind_project(library_record)

    async def load(_source_id: str) -> IngestSource:
        return FOLDER

    async def aclose() -> None:
        return None

    base = 'src.services.curation.bulk_ingest'
    monkeypatch.setattr(jobs_c, 'bound_project', bound)
    monkeypatch.setattr(f'{base}.sources.load_source', load)
    monkeypatch.setattr(
        f'{base}.sources.source_queue', lambda _s: SimpleNamespace(release_claims=lambda: None)
    )
    monkeypatch.setattr(
        f'{base}.sender.url_sender', lambda *_a, **_k: SimpleNamespace(aclose=aclose)
    )
    monkeypatch.setattr(f'{base}.runner.BulkIngestRun', _Run)
    monkeypatch.setattr(f'{base}.ledger.DbLedger', lambda *_a, **_k: None)

    async def no_people_run(*_a: Any) -> bool:
        return False

    monkeypatch.setattr(people_chain, 'start_after_run', no_people_run)
    monkeypatch.setattr(stack_chain, 'start_after_run', no_people_run)
    monkeypatch.setattr(meanings_chain, 'start_after_run', no_people_run)
    return jobs_c.bulk_ingest_run


def _ctx() -> Any:
    return SimpleNamespace(
        params={
            'source_id': str(uuid.uuid4()),
            'scan': False,
            'options': {'source_tag': 't', 'batch_size': 2, 'concurrency': 1},
        },
        resume_from=None,
        cancelled=lambda: False,
        job_id=RUN,
        project_id=PROJECT,
        project_slug='memories',
        session=None,
        fencing_token=1,
    )


@pytest.mark.asyncio
async def test_a_finished_library_run_starts_the_metadata_scan(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    seen: list[tuple[Any, Any]] = []

    async def start(project_id: Any, run_id: Any) -> bool:
        seen.append((project_id, run_id))
        return True

    monkeypatch.setattr(chain, 'start_after_run', start)

    await handler(_ctx())

    assert seen == [(PROJECT, RUN)]


@pytest.mark.asyncio
async def test_a_cancelled_run_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    seen: list[Any] = []

    async def start(*args: Any) -> bool:
        seen.append(args)
        return True

    monkeypatch.setattr(chain, 'start_after_run', start)
    monkeypatch.setattr(
        _Run, 'result', {'failed': 0, 'unreadable': 0, 'unaccounted': 0, 'cancelled': True}
    )

    await handler(_ctx())

    assert seen == []


@pytest.mark.asyncio
async def test_a_refused_start_does_not_fail_the_finished_run(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    from src.core.exceptions import RequestRejectedError

    async def refuse(*_a: Any) -> bool:
        raise RequestRejectedError(503, {'error': 'queue_unavailable'})

    monkeypatch.setattr(chain, 'start_after_run', refuse)

    result = await handler(_ctx())

    assert result is not None, 'the photo run is done; the hourly tick starts the scan'


@pytest.mark.asyncio
async def test_a_finished_library_run_starts_the_people_grouping_even_when_the_scan_is_refused(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    from src.core.exceptions import RequestRejectedError

    seen: list[tuple[Any, Any]] = []

    async def refuse(*_a: Any) -> bool:
        raise RequestRejectedError(503, {'error': 'queue_unavailable'})

    async def start(project_id: Any, run_id: Any) -> bool:
        seen.append((project_id, run_id))
        return True

    monkeypatch.setattr(chain, 'start_after_run', refuse)
    monkeypatch.setattr(people_chain, 'start_after_run', start)

    await handler(_ctx())

    assert seen == [(PROJECT, RUN)]


@pytest.mark.asyncio
async def test_a_cancelled_run_starts_no_people_grouping(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    seen: list[Any] = []

    async def start(*args: Any) -> bool:
        seen.append(args)
        return True

    monkeypatch.setattr(people_chain, 'start_after_run', start)
    monkeypatch.setattr(
        _Run, 'result', {'failed': 0, 'unreadable': 0, 'unaccounted': 0, 'cancelled': True}
    )

    await handler(_ctx())

    assert seen == []


@pytest.mark.asyncio
async def test_a_finished_library_run_starts_the_first_stack_build_and_a_cancelled_one_does_not(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    seen: list[tuple[Any, Any]] = []

    async def start(project_id: Any, run_id: Any) -> bool:
        seen.append((project_id, run_id))
        return True

    async def no_scan(*_a: Any) -> bool:
        return False

    monkeypatch.setattr(chain, 'start_after_run', no_scan)
    monkeypatch.setattr(stack_chain, 'start_after_run', start)

    await handler(_ctx())
    assert seen == [(PROJECT, RUN)]

    monkeypatch.setattr(
        _Run, 'result', {'failed': 0, 'unreadable': 0, 'unaccounted': 0, 'cancelled': True}
    )
    await handler(_ctx())
    assert seen == [(PROJECT, RUN)], 'a canceled run starts no build'
