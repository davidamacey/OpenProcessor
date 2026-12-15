"""The end of a re-index run: what it records and when it calls the library switch.

A build marked ``switch`` calls ``promote_when_built`` after its run is finished (``finished_at``
set), because the switch promotes only finished, complete runs; a build that is not marked never
does. A run over no subjects records ``docs_total = 0`` at its end, so the switch can see it as
complete. The registry and the run rows are stand-ins; the end to end run is ``test_reindex_resume.py``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project
from src.config.projects import ProjectRecord, resources_for_new
from src.domain.embedding_spaces import Status, Target
from src.services.embedding_spaces import reindex, switch
from src.services.embedding_spaces.reindex import EmbeddingReindexParams, ReindexMode
from tests.embedding_spaces._switch_world import KEY_CLIP, PROJECT, space


if TYPE_CHECKING:
    from src.services.embedding_spaces.reindex import Encoder, ReindexIndex


SLUG = 'photos'


def _record() -> ProjectRecord:
    now = dt.datetime.now(dt.UTC).isoformat()
    record = ProjectRecord(
        slug=SLUG,
        display_name=SLUG,
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(SLUG, base_curation_config()),
    )
    return dataclasses.replace(record, id=PROJECT)


class _Registry:
    async def ensure_fresh(self) -> None:
        return None

    def get(self, slug: str) -> ProjectRecord | None:
        return _record() if slug == SLUG else None


class _Calls:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.order: list[str] = []
        self.counts: dict[str, Any] = {}

        async def record_counts(_s: Any, _job: Any, **counts: Any) -> None:
            self.order.append('counts')
            self.counts = counts

        async def finish_run(_s: Any, _job: Any) -> None:
            self.order.append('finish')

        async def mark_ready(*_a: Any, **_k: Any) -> None:
            self.order.append('ready')

        async def verify(*_a: Any, **_k: Any) -> None:
            self.order.append('verify')

        async def promote_when_built(project: uuid.UUID) -> bool:
            assert project == PROJECT
            self.order.append('promote')
            return True

        class _Session:
            async def __aenter__(self) -> Any:
                return object()

            async def __aexit__(self, *_a: Any) -> None:
                return None

        monkeypatch.setattr(reindex.reindex_runs, 'record_counts', record_counts)
        monkeypatch.setattr(reindex.reindex_runs, 'finish_run', finish_run)
        monkeypatch.setattr(reindex.spaces, 'mark_ready', mark_ready)
        monkeypatch.setattr(reindex, '_verify', verify)
        monkeypatch.setattr(reindex, 'async_session_factory', lambda: _Session)
        monkeypatch.setattr(switch, 'promote_when_built', promote_when_built)
        monkeypatch.setattr('src.services.jobs.bound.get_project_registry', _Registry)


class _Index:
    async def finish(self, _space: Any) -> None:
        return None


def _ctx() -> Any:
    @asynccontextmanager
    async def session() -> Any:
        yield object()

    return SimpleNamespace(
        project_id=PROJECT, project_slug=SLUG, job_id=uuid.uuid4(), session=session
    )


async def _finish(*, switch_flag: bool, cursor: reindex.Cursor) -> None:
    params = EmbeddingReindexParams(
        space_key=KEY_CLIP,
        target=Target.FRAME,
        mode=ReindexMode.BUILD,
        batch_size=64,
        switch=switch_flag,
    )
    await reindex._finish(
        _ctx(),
        params,
        space(Target.FRAME, KEY_CLIP, status=Status.BUILDING),
        cast('ReindexIndex', _Index()),
        cast('Encoder', object()),
        cursor,
    )


@pytest.mark.asyncio
async def test_a_switch_build_calls_the_promote_after_its_run_is_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch)
    await _finish(switch_flag=True, cursor=reindex.Cursor(total=10, done=10))
    assert calls.order == ['counts', 'verify', 'ready', 'finish', 'promote']


@pytest.mark.asyncio
async def test_a_build_that_is_not_a_switch_never_calls_the_promote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch)
    await _finish(switch_flag=False, cursor=reindex.Cursor(total=10, done=10))
    assert calls.order == ['counts', 'verify', 'ready', 'finish']


@pytest.mark.asyncio
async def test_a_run_over_no_subjects_records_a_total_of_zero_at_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch)
    await _finish(switch_flag=True, cursor=reindex.Cursor(total=0))
    assert (calls.counts['total'], calls.counts['done'], calls.counts['failed']) == (0, 0, 0)
    assert calls.order[-2:] == ['finish', 'promote']


@pytest.mark.unbound
@pytest.mark.asyncio
async def test_the_promote_runs_with_the_jobs_project_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flip queues the library's dependents (the meanings build reads the bound project's
    document): a worker job binds no project of its own, so the finish binds it for the promote."""
    calls = _Calls(monkeypatch)
    seen: list[str] = []

    async def promote_when_built(project: uuid.UUID) -> bool:
        seen.append(current_project().record.slug)
        return True

    monkeypatch.setattr(switch, 'promote_when_built', promote_when_built)
    await _finish(switch_flag=True, cursor=reindex.Cursor(total=10, done=10))
    assert seen == [SLUG]
    assert calls.order[-1] == 'finish'
