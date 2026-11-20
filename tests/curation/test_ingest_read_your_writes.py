"""Read-your-writes of the open-vocabulary pass: its stamps are written in one bulk with
``refresh=wait_for``, so the drain's search sees every stamped image. (An ingest refreshes nothing:
a photo is on the record when its commit returns, lane S1a-ii.)"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.services.curation import open_vocab_ingest


class _Bulk:
    def __init__(self, order: list[str]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._order = order

    async def bulk(self, *, body: list[dict[str, Any]], refresh: Any = False) -> dict[str, Any]:
        self._order.append('bulk')
        self.calls.append({'body': body, 'refresh': refresh})
        return {
            'errors': False,
            'items': [{'update': {'status': 200}} for _ in body[::2]],
        }

    async def update(self, **_kw: Any) -> None:
        raise AssertionError('one update per image: the stamps go in one bulk')


@pytest.mark.asyncio
async def test_the_open_vocab_stamps_are_one_bulk_visible_before_the_drain_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    fake = _Bulk(order)

    async def active() -> Any:
        return (SimpleNamespace(run_on_ingest=True), 1)

    async def start() -> bool:
        order.append('drain')
        return True

    monkeypatch.setattr(open_vocab_ingest, 'current_active_set', active)
    monkeypatch.setattr(open_vocab_ingest, 'start_drain', start)
    assert await open_vocab_ingest.schedule_open_vocab_after_ingest(
        cast('Any', fake), ['i1', 'i2', 'i3']
    )
    [call] = fake.calls
    assert call['refresh'] == 'wait_for'
    assert [a['update']['_id'] for a in call['body'][::2]] == ['i1', 'i2', 'i3']
    assert all(d['doc']['open_vocab_status'] == 'pending' for d in call['body'][1::2])
    assert order == ['bulk', 'drain']
