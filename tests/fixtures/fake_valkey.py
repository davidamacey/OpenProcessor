"""An in-memory stand-in for the redis-py asyncio client calls the API makes."""

from __future__ import annotations

import redis


class FakeValkey:
    """``set``, ``get``, ``getdel`` and ``aclose`` over a dict that several clients can share.

    ``down`` makes every call raise the connection error a stopped server gives. The instance is
    callable and answers itself, so it can stand in for a ``valkey_client`` factory.
    """

    def __init__(self, data: dict[str, tuple[str, int | None]] | None = None) -> None:
        self.data: dict[str, tuple[str, int | None]] = {} if data is None else data
        self.down = False

    def __call__(self) -> FakeValkey:
        return self

    @property
    def store(self) -> dict[str, str]:
        """Each key's value."""
        return {key: value for key, (value, _ex) in self.data.items()}

    @property
    def ttl(self) -> dict[str, int]:
        """Each key's expiry in seconds, for the keys that were set with one."""
        return {key: ex for key, (_value, ex) in self.data.items() if ex is not None}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._up()
        self.data[key] = (value, ex)
        return True

    async def get(self, key: str) -> str | None:
        self._up()
        found = self.data.get(key)
        return None if found is None else found[0]

    async def getdel(self, key: str) -> str | None:
        self._up()
        found = self.data.pop(key, None)
        return None if found is None else found[0]

    async def aclose(self) -> None:
        return None

    def _up(self) -> None:
        if self.down:
            raise redis.ConnectionError('valkey is down')
