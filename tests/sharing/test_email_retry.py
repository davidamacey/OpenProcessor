"""What a failed send does to its outbox rows (chapter 15 L-EM): a transient answer keeps them for a later try with
the documented delays, a permanent one (RFC 5321 section 4.2.1, a 5yz reply) ends them at once. The statements are
recorders; the database tier is ``test_email_tick.py``."""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.share_words import RETRY_DELAYS
from src.services.periodic import share_notify


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

NOW = dt.datetime(2026, 12, 6, 12, 0, tzinfo=dt.UTC)


def _unit(*attempts: int) -> share_notify.Unit:
    rows: Any = tuple(SimpleNamespace(outbox_key=i, attempts=n) for i, n in enumerate(attempts, 1))
    return share_notify.Unit(rows)


@pytest.fixture
def failures(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    written: list[dict[str, Any]] = []

    @asynccontextmanager
    async def tx() -> AsyncIterator[object]:
        yield object()

    async def fail(_session: Any, key: int, **values: Any) -> None:
        written.append({'key': key, **values})

    monkeypatch.setattr(share_notify, '_tx', tx)
    monkeypatch.setattr(share_notify.notifications, 'fail', fail)
    return written


@pytest.mark.asyncio
async def test_a_transient_failure_moves_each_row_later_by_its_own_delay(
    failures: list[dict[str, Any]],
) -> None:
    await share_notify._failed(_unit(0, 1), 'smtp_refused', NOW)
    assert [f['retry_at'] for f in failures] == [NOW + RETRY_DELAYS[0], NOW + RETRY_DELAYS[1]]


@pytest.mark.asyncio
async def test_a_permanent_failure_ends_every_row_now(failures: list[dict[str, Any]]) -> None:
    await share_notify._failed(_unit(0, 1), 'smtp_refused', NOW, permanent=True)
    assert [f['retry_at'] for f in failures] == [None, None]
    assert {f['code'] for f in failures} == {'smtp_refused'}
