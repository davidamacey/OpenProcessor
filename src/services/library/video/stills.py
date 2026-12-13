"""The kept stills of videos as bytes: the one reader of the store that the video jobs and the still route share."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths


ReadStill = Callable[[str], Awaitable[bytes]]
"""``read_still(key)``: the bytes of the kept still stored under the derived ``key``."""


def still_reader() -> ReadStill:
    """A reader of the local store's kept stills; each read runs in a thread, never on the event loop."""
    store = build_rooted_store(storage_root_paths())

    async def read_still(key: str) -> bytes:
        def read() -> bytes:
            with store.open_read(key) as handle:
                data: bytes = handle.read()
            return data

        return await asyncio.to_thread(read)

    return read_still
