"""``SingleRangeFileResponse`` sends a video in 1 MiB chunks and a range that crosses chunk edges is exact.

The default 64 KiB chunk made a 4 MB range 64 ASGI messages and thread hops; the gate run of 20 players
showed the API process at 7 cores. The bytes of a range must not change with the chunk size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from src.routers.curation._range_send import SingleRangeFileResponse


if TYPE_CHECKING:
    from pathlib import Path

    from starlette.requests import Request
    from starlette.responses import Response

CHUNK = 1024 * 1024
DATA = bytes(i % 251 for i in range(2 * CHUNK + 777))


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    path = tmp_path / 'clip.mp4'
    path.write_bytes(DATA)

    async def send(_request: Request) -> Response:
        return SingleRangeFileResponse(path, media_type='video/mp4')

    return TestClient(Starlette(routes=[Route('/f', send)]))


def test_a_video_is_sent_in_one_mebibyte_chunks() -> None:
    assert SingleRangeFileResponse.chunk_size == CHUNK


@pytest.mark.parametrize(
    ('start', 'end'),
    [(0, 99), (CHUNK - 10, CHUNK + 10), (CHUNK, 2 * CHUNK - 1), (CHUNK + 5, len(DATA) - 1)],
)
def test_a_range_over_chunk_edges_is_exact(client: TestClient, start: int, end: int) -> None:
    answer = client.get('/f', headers={'Range': f'bytes={start}-{end}'})
    assert answer.status_code == 206
    assert answer.content == DATA[start : end + 1]


def test_an_open_ended_range_returns_the_rest(client: TestClient) -> None:
    answer = client.get('/f', headers={'Range': f'bytes={CHUNK - 1}-'})
    assert answer.status_code == 206
    assert answer.content == DATA[CHUNK - 1 :]
