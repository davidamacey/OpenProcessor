"""The daily prune: cut-offs, batches and the lock (the statements are planned in tests/db/test_accounts_plans.py)."""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.db.repos import accounts, api_keys
from src.domain.access import AUDIT_RETENTION
from src.services.periodic import accounts_prune


NOW = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC)


class _Fake:
    def __init__(self, held: bool = True) -> None:
        self.held = held
        self.calls: list[tuple[str, dt.datetime]] = []
        self.session_batches = [accounts.PRUNE_BATCH, 17]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @asynccontextmanager
        async def tick_lock(_class: int, _obj: int = 0) -> Any:
            yield self.held

        class Factory:
            def __call__(self) -> Any:
                return self

            async def __aenter__(self) -> object:
                return object()

            async def __aexit__(self, *_exc: object) -> None:
                return None

        @asynccontextmanager
        async def deployment_tx(_session: object, _reason: str) -> Any:
            yield _session

        async def sessions(_s: object, before: dt.datetime) -> int:
            self.calls.append(('sessions', before))
            return self.session_batches.pop(0)

        async def flows(_s: object, before: dt.datetime) -> int:
            self.calls.append(('flows', before))
            return 3

        async def job_keys(_s: object, before: dt.datetime) -> int:
            self.calls.append(('job_keys', before))
            return 4

        async def audit(_s: object, before: dt.datetime) -> int:
            self.calls.append(('audit', before))
            return 9

        monkeypatch.setattr(accounts_prune, 'tick_lock', tick_lock)
        monkeypatch.setattr(accounts_prune, 'async_session_factory', lambda: Factory())
        monkeypatch.setattr(accounts_prune, 'deployment_tx', deployment_tx)
        monkeypatch.setattr(accounts, 'delete_expired_sessions', sessions)
        monkeypatch.setattr(accounts, 'delete_expired_flows', flows)
        monkeypatch.setattr(api_keys, 'delete_dead_job_keys', job_keys)
        monkeypatch.setattr(accounts, 'prune_audit', audit)


@pytest.mark.asyncio
async def test_full_batches_repeat_until_a_short_one_and_every_cut_off_is_right(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Fake()
    fake.install(monkeypatch)
    report = await accounts_prune.tick(now=NOW)
    assert (report.sessions, report.flows, report.job_keys, report.audit) == (
        accounts.PRUNE_BATCH + 17,
        3,
        4,
        9,
    )
    assert [name for name, _ in fake.calls] == [
        'sessions',
        'sessions',
        'flows',
        'job_keys',
        'audit',
    ]
    cut = dict(fake.calls)
    assert cut['sessions'] == NOW - accounts_prune.SESSION_HISTORY
    assert cut['flows'] == NOW - accounts_prune.FLOW_HISTORY
    assert cut['job_keys'] == NOW - accounts_prune.JOB_KEY_HISTORY
    assert dt.timedelta(days=30) == accounts_prune.JOB_KEY_HISTORY
    assert cut['audit'] == NOW - AUDIT_RETENTION


@pytest.mark.asyncio
async def test_a_tick_that_does_not_hold_the_lock_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Fake(held=False)
    fake.install(monkeypatch)
    report = await accounts_prune.tick(now=NOW)
    assert report.skipped_busy is True
    assert fake.calls == []
