"""A full connection pool of the photo-path client fails fast.

httpx (https://www.python-httpx.org/advanced/timeouts/): a single timeout value also sets the
``pool`` timeout, the wait for a free connection; ``Limits(max_connections=)`` is what fills the
pool (https://www.python-httpx.org/advanced/resource-limits/). The front held one call, the pool
had one connection, and the next call would have waited the whole 120 s read timeout for it.
"""

from __future__ import annotations

import asyncio
import contextlib
import time

import pytest

from src.clients import photo_path, photo_path_errors


async def _never_answers(_reader: asyncio.StreamReader, _writer: asyncio.StreamWriter) -> None:
    await asyncio.sleep(30)


@pytest.mark.asyncio
async def test_a_full_pool_is_a_photo_path_error_within_the_pool_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(photo_path, 'MAX_CONNECTIONS', 1)
    monkeypatch.setattr(photo_path, 'POOL_TIMEOUT_SECONDS', 0.2)
    server = await asyncio.start_server(_never_answers, '127.0.0.1', 0)
    port = server.sockets[0].getsockname()[1]
    client = photo_path.PhotoPathClient(f'http://127.0.0.1:{port}')
    holder = asyncio.create_task(client.fingerprint(['store/a']))
    try:
        await asyncio.sleep(0.2)  # the first call has its connection and waits for the answer
        started = time.monotonic()
        with pytest.raises(photo_path_errors.PhotoPathUnavailableError) as caught:
            await asyncio.wait_for(client.fingerprint(['store/b']), timeout=30)
        # far below the 120 s read timeout a full pool would otherwise hold the call for
        assert time.monotonic() - started < 10
        assert 'PoolTimeout' in str(caught.value)
    finally:
        holder.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await holder
        await client.aclose()
        server.close()
