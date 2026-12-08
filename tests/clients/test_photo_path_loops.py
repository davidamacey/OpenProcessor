"""A worker that starts an event loop per task must not leak one connection pool per task."""

from __future__ import annotations

import asyncio

import httpx

from src.clients.photo_path import PhotoPathClient


def _client() -> PhotoPathClient:
    handler = httpx.MockTransport(lambda _request: httpx.Response(200, json={'results': []}))
    return PhotoPathClient('http://front', transport=handler)


def test_the_client_of_a_finished_loop_is_closed_when_the_next_loop_asks() -> None:
    front = _client()
    first = asyncio.run(front._client())
    assert not first.is_closed  # the loop is gone, the pool is not
    second = asyncio.run(front._client())
    assert first.is_closed
    assert second is not first
    assert not second.is_closed


def test_one_loop_keeps_one_client() -> None:
    front = _client()

    async def twice() -> bool:
        return await front._client() is await front._client()

    assert asyncio.run(twice())
