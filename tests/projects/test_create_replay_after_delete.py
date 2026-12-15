"""A repeated project create (same ``Idempotency-Key``) whose project was deleted since.

The draft "The Idempotency-Key HTTP Header Field" (draft-ietf-httpapi-idempotency-key-header) asks
for an answer consistent with the request having completed; the first create's project is gone, so
there is no row to replay. The answer is 409 ``idempotency_key_spent`` (never a 404 that names no
route problem), while a replay of a project that still exists answers its stored row.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.projects import lifecycle
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.services.jobs.service import StartResult


JOB_ID = uuid.UUID(int=7)


def _replay(monkeypatch: pytest.MonkeyPatch, stored: object | None) -> None:
    async def start_job(_session, _kind, _project, **_rest):
        # a repeat: the job is the first one and ``with_rows`` is not called
        return SimpleNamespace(created=False, job=SimpleNamespace(id=JOB_ID))

    async def find_row(_slug: str) -> object | None:
        return stored

    monkeypatch.setattr(lifecycle, 'start_job', start_job)
    monkeypatch.setattr(lifecycle, 'find_row', find_row)


def _create() -> tuple[StartResult, object]:
    return asyncio.run(
        lifecycle.start_project_create(
            fake_session(),
            slug='gate-rt',
            display_name='Gate',
            idempotency_key='a-key-of-some-length',
        )
    )


def test_a_replay_whose_project_was_deleted_is_a_409_naming_the_spent_key(monkeypatch) -> None:
    _replay(monkeypatch, None)
    with pytest.raises(RequestRejectedError) as caught:
        _create()
    assert caught.value.status_code == 409
    body = caught.value.detail
    assert body['error'] == 'idempotency_key_spent'
    assert body['project'] == 'gate-rt'
    assert 'send a new key' in body['message']


def test_a_replay_of_a_project_that_still_exists_answers_its_stored_row(monkeypatch) -> None:
    row = object()
    _replay(monkeypatch, row)
    started, found = _create()
    assert found is row
    assert started.created is False
