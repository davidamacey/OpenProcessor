"""The "N new in the album" email counts what the share lists: photos and videos (plan 15 section 4.12).

Offline: the share rule and the count statement are stood in for; the rule the count is handed is the test. The
statement itself, against a video row, is ``tests/sharing/test_email_tick.py`` (``-m db``, pending the wave run).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.projects import ProjectRecord
from src.db.repos import notifications
from src.services.library.memories.eligibility import PHOTO_ONLY, SharedEligibility
from src.services.periodic import share_notify
from src.services.periodic.share_notify import Facts, Unit
from tests._fake_args import fake_as


SHARE = uuid.uuid4()
PROJECT = uuid.uuid4()
RULE = SharedEligibility(('visible', 'processed', PHOTO_ONLY), {'xe_1': 1})


@asynccontextmanager
async def _tx(_session: Any, _project: Any) -> Any:
    yield


@pytest.mark.asyncio
async def test_the_digest_count_is_taken_under_the_rule_that_serves_videos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: dict[str, Any] = {}

    async def eligibility(_session: Any, _project: Any) -> SharedEligibility:
        return RULE

    async def count_shared(_session: Any, **kw: Any) -> int:
        asked.update(kw)
        return 3

    @asynccontextmanager
    async def session() -> Any:
        yield object()

    monkeypatch.setattr(share_notify, 'shared_eligibility', eligibility)
    monkeypatch.setattr(share_notify, 'project_tx', _tx)
    monkeypatch.setattr(share_notify, 'async_session_factory', lambda: session)
    monkeypatch.setattr(share_notify, 'bind_project', lambda _record: nullcontext())
    monkeypatch.setattr(notifications, 'count_shared', count_shared)
    row = SimpleNamespace(
        payload={'share_id': str(SHARE), 'photo_ids': [str(uuid.uuid4()), str(uuid.uuid4())]}
    )
    facts = SimpleNamespace(shares={SHARE: notifications.ShareFact(SHARE, PROJECT, 7, 'Holiday')})
    unit = SimpleNamespace(head=row, rows=(row,))
    records = fake_as(dict[uuid.UUID, ProjectRecord], {PROJECT: object()})

    assert await share_notify._count(fake_as(Unit, unit), fake_as(Facts, facts), records) == 3
    assert PHOTO_ONLY not in asked['where_shared']
    assert tuple(asked['where_shared']) == ('visible', 'processed')
