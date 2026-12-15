"""The request's ``Idempotency-Key`` reaches the first job that request starts, once."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from src.services.jobs import request_key, service
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest


class _SeenError(Exception):
    def __init__(self, key: str | None) -> None:
        self.key = key


async def _start(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> str | None:
    async def fake_insert(*_a: Any, idempotency_key: str | None, **_k: Any) -> Any:
        raise _SeenError(idempotency_key)

    monkeypatch.setattr(service, '_insert', fake_insert)
    try:
        await service.start_job(
            fake_session(), 'x', uuid.uuid4(), outbox=service.Outbox(), **kwargs
        )
    except _SeenError as seen:
        return seen.key
    raise AssertionError('the start did not reach the insert')


def test_the_first_start_takes_the_bound_key(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> list[str | None]:
        request_key.bind('request-key-1')
        return [await _start(monkeypatch), await _start(monkeypatch)]

    assert asyncio.run(run()) == ['request-key-1', None]


def test_an_explicit_key_wins_and_keeps_the_bound_one(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> list[str | None]:
        request_key.bind('request-key-1')
        return [await _start(monkeypatch, idempotency_key='own-key-12'), await _start(monkeypatch)]

    assert asyncio.run(run()) == ['own-key-12', 'request-key-1']


def test_no_bound_key_means_none(monkeypatch: pytest.MonkeyPatch) -> None:
    assert asyncio.run(_start(monkeypatch)) is None
