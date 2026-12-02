"""The client's ``adopt_upload``: the one call L-UP's finish hook makes to take a phone upload into landing."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from pydantic import ValidationError
from tenacity import wait_none

from src.clients import photo_path
from src.clients.photo_path import LAND_READ_TIMEOUT_SECONDS, PhotoPathClient
from src.clients.photo_path_errors import PhotoPathRefusedError, PhotoPathUnavailableError
from src.schemas.curation.phone import AdoptAnswer, AdoptRequest


if TYPE_CHECKING:
    from collections.abc import Callable

SHA = 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'
PATH = '/data/store/phone-uploads/12-0f3a9c1e'
ANSWER = {
    'landing_key': 'landing/7/0f3a9c1e5b7d.jpg',
    'sha256': SHA,
    'imohash': '1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c',
    'size': 3_481_920,
}


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> PhotoPathClient:
    return PhotoPathClient('http://front', transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(photo_path, 'RETRY_WAIT', wait_none())


@pytest.mark.asyncio
async def test_adopt_upload_posts_the_wire_request_and_returns_the_answer() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ANSWER)

    answer = await _client(handler).adopt_upload(7, PATH, SHA)

    assert answer == AdoptAnswer(**ANSWER)
    (request,) = seen
    assert request.url.path == '/internal/photo-path/v1/adopt_upload'
    body = json.loads(request.content)
    assert body == {'project_key': 7, 'path': PATH, 'expect_sha256': SHA}
    assert AdoptRequest(**body).project_key == 7
    assert request.extensions['timeout']['read'] == LAND_READ_TIMEOUT_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize('code', ['digest_mismatch', 'not_allowed', 'cross_device', 'not_found'])
async def test_a_refused_adopt_names_the_front_s_code(code: str) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={'detail': {'error': code, 'message': 'no'}})

    with pytest.raises(PhotoPathRefusedError) as raised:
        await _client(handler).adopt_upload(7, PATH, SHA)
    assert raised.value.code == code


@pytest.mark.asyncio
async def test_a_request_the_front_would_422_is_refused_before_it_is_sent() -> None:
    sent: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=ANSWER)

    client = _client(handler)
    for project_key, path, sha in [
        (0, PATH, SHA),
        (7, '', SHA),
        (7, PATH, SHA.upper()),
        (7, PATH, 'ab'),
    ]:
        with pytest.raises(ValidationError):
            await client.adopt_upload(project_key, path, sha)
    assert sent == []


@pytest.mark.asyncio
async def test_an_answer_that_is_not_an_adopt_answer_is_refused() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'landing_key': 'x'})

    with pytest.raises(ValidationError):
        await _client(handler).adopt_upload(7, PATH, SHA)


@pytest.mark.asyncio
async def test_a_front_that_is_busy_is_unavailable_after_the_bounded_retries() -> None:
    calls: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503)

    with pytest.raises(PhotoPathUnavailableError):
        await _client(handler).adopt_upload(7, PATH, SHA)
    assert len(calls) == photo_path.RETRIES + 1
