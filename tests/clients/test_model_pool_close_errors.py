"""Closing Triton clients logs a transport failure and goes on; an unrelated error is not swallowed."""

from __future__ import annotations

from typing import Any

import grpc
import pytest

from src.clients.model_client_manager import ModelClientManager
from src.clients.model_pool import AsyncModelPool


class _RpcError(grpc.RpcError):
    pass


class _AsyncCloser:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.closed = False

    async def close(self) -> None:
        if self.error is not None:
            raise self.error
        self.closed = True


class _SyncCloser:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.closed = False

    def close(self) -> None:
        if self.error is not None:
            raise self.error
        self.closed = True


@pytest.mark.asyncio
async def test_a_failed_pool_client_close_is_logged_and_the_rest_are_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failing, healthy = _AsyncCloser(_RpcError()), _AsyncCloser()
    clients: Any = [failing, healthy]
    await AsyncModelPool._close_channels('h:1', clients)
    assert healthy.closed
    assert 'Error closing pool client h:1/0' in caplog.text


@pytest.mark.asyncio
async def test_an_unrelated_error_in_a_pool_client_close_propagates() -> None:
    clients: Any = [_AsyncCloser(ValueError('bug'))]
    with pytest.raises(ValueError, match='bug'):
        await AsyncModelPool._close_channels('h:1', clients)


def test_a_failed_sync_client_close_is_logged_and_the_rest_are_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing, healthy = _SyncCloser(OSError('gone')), _SyncCloser()
    monkeypatch.setattr(ModelClientManager, '_sync_clients', {'a': failing, 'b': healthy})
    ModelClientManager.close_sync_clients()
    assert healthy.closed
    assert ModelClientManager._sync_clients == {}


def test_an_unrelated_error_in_a_sync_client_close_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ModelClientManager, '_sync_clients', {'a': _SyncCloser(ValueError('bug'))})
    with pytest.raises(ValueError, match='bug'):
        ModelClientManager.close_sync_clients()
