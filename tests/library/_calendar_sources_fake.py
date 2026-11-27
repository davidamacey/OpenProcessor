"""A fake of the calendar-source repository for the tests of the switches and of the trust offers."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any


_KEYS = {
    'auto_album_min_photos': 'album',
    'auto_accept_min_score': 'accept',
    'trust_offer_dismissed': 'dismissed',
}


class Tx:
    """``project_tx`` that opens nothing."""

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


class SourcesRepo:
    """The sources of one account over a dict, with the limits the switches write."""

    def __init__(self, *, seeded: bool = True) -> None:
        self.account = SimpleNamespace(account_key=1, account_id=uuid.uuid4())
        self.rows: dict[uuid.UUID, dict[str, Any]] = {}
        self.writes: list[tuple[list[uuid.UUID], bool, dict[str, Any]]] = []
        if seeded:
            self.add(album=20, accept=0.9)
            self.add()

    def add(self, **over: Any) -> uuid.UUID:
        source_id = uuid.uuid4()
        self.rows[source_id] = {
            'enabled': True,
            'album': None,
            'accept': None,
            'dismissed': None,
            **over,
        }
        return source_id

    async def get_account(self, session: Any, project: Any, account_id: Any) -> Any:
        return self.account

    async def sources_of(self, session: Any, project: Any, account_key: int) -> list[Any]:
        return [
            SimpleNamespace(
                source_key=i,
                source_id=sid,
                title=f't{i}',
                enabled=v['enabled'],
                time_zone='UTC',
                full_synced_at=None,
                auto_album_min_photos=v['album'],
                auto_accept_min_score=v['accept'],
                trust_offer_dismissed=v['dismissed'],
            )
            for i, (sid, v) in enumerate(self.rows.items())
        ]

    async def set_enabled(
        self,
        session: Any,
        project: Any,
        account_key: int,
        ids: list[uuid.UUID],
        enabled: bool,
        *,
        limits: dict[str, Any] | None = None,
    ) -> None:
        self.writes.append((list(ids), enabled, dict(limits or {})))
        for sid in ids:
            self.rows[sid]['enabled'] = enabled
            for column, value in (limits or {}).items():
                self.rows[sid][_KEYS[column]] = value
