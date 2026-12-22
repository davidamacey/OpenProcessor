"""How a send ends: a photo or still that could not be copied is named in the result and the job ends with errors; a
photo put in the trash after the send was asked for is left out when its page is copied.

Offline: the copy and the still phase are fakes; the job body and ``still_sendable`` are the real ones.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from jobs_fakes import FakeJobContext

from src.db.repos import library_trash
from src.services.library import send_to_project as send
from src.services.library.video.send_stills import StillCounts
from src.services.projects.combine import job
from src.services.projects.combine.selection import SendSelection
from src.tasks.runtime.context import JobResult
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest


def _run(monkeypatch: pytest.MonkeyPatch, report: dict[str, int], stills: StillCounts) -> Any:
    library, target = SimpleNamespace(slug='lib'), SimpleNamespace(slug='cars')

    async def lookup(slug: str) -> Any:
        return library if slug == 'lib' else target

    async def run_combine(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {'report': report}

    async def send_stills(*_a: Any, **_k: Any) -> StillCounts:
        return stills

    async def location(_target: Any) -> str:
        return 'store'

    monkeypatch.setattr(job, '_lookup', lookup)
    monkeypatch.setattr(job, '_target_when_active', lambda _ctx, _slug: lookup('cars'))
    monkeypatch.setattr(job, 'run_combine', run_combine)
    monkeypatch.setattr(job, 'send_stills', send_stills)
    monkeypatch.setattr(job, '_location_policy_of', location)
    monkeypatch.setattr(
        job, 'load_plan', lambda *_a: SimpleNamespace(mapping=SimpleNamespace(target_classes=[]))
    )
    params = {
        'send': SendSelection((1, 2), include_items=True, existing_target=True).to_params(),
        'target_slug': 'cars',
        'document': {},
    }
    return asyncio.run(job.run_send_job(FakeJobContext(params, project_slug='lib')))


def test_a_photo_that_could_not_be_copied_is_counted_and_the_job_ends_with_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done = _run(monkeypatch, {'images_copied': 1, 'images_failed': 2}, StillCounts())

    assert isinstance(done, JobResult)
    assert done.with_errors
    assert done.result is not None
    assert (done.result['n_photos_copied'], done.result['n_photos_failed']) == (1, 2)


def test_a_failed_still_ends_the_job_with_errors_too(monkeypatch: pytest.MonkeyPatch) -> None:
    done = _run(monkeypatch, {'images_copied': 1}, StillCounts(failed=1))

    assert isinstance(done, JobResult)
    assert done.with_errors
    assert done.result is not None
    assert (done.result['n_photos_failed'], done.result['n_video_stills_failed']) == (0, 1)


def test_a_send_that_copied_everything_ends_as_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    done = _run(monkeypatch, {'images_copied': 2}, StillCounts())

    assert isinstance(done, dict)
    assert done['n_photos_failed'] == 0


async def _none_hidden(_s: Any, _p: uuid.UUID, _keys: Sequence[int]) -> set[int]:
    return set()


def test_a_photo_trashed_after_the_request_is_not_sendable_at_the_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scope(*_a: Any, **_k: Any) -> str:
        return 'scope'

    async def every_photo_kept(_s: Any, _scope: Any, keys: Sequence[int]) -> list[int]:
        return list(keys)

    async def trashed(_s: Any, _p: uuid.UUID, keys: Sequence[int]) -> dict[int, dt.datetime]:
        return {k: dt.datetime(2026, 12, 21, tzinfo=dt.UTC) for k in keys if k == 2}

    monkeypatch.setattr(send.query, 'library_scope', scope)
    monkeypatch.setattr(send, 'created_photo_keys', every_photo_kept)
    monkeypatch.setattr(library_trash, 'hidden_of', _none_hidden)
    monkeypatch.setattr(library_trash, 'trashed_at_of', trashed)

    kept = asyncio.run(send.still_sendable(fake_session(), uuid.UUID(int=3), [1, 2, 3]))

    assert kept == [1, 3]
