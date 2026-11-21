"""Read-your-writes of the open-vocabulary pass: its stamps are written in one bulk with
``refresh=wait_for``, so the drain's search sees every stamped image. (An ingest refreshes nothing:
a photo is on the record when its commit returns, lane S1a-ii.)"""

from __future__ import annotations

from typing import Any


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
