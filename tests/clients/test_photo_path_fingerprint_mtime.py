"""The front's ``fingerprint`` answer carries ``mtime_ns``, the modification time of the file it
hashed, and the client keeps it on the :class:`ContentRef` so that the file version
(``"<mtime_ns>:<size>"``) belongs to the hashed bytes and no caller sends it
(``docs/design/changed_file_same_photo_plan.md`` section 3)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.clients.photo_path import PhotoPathClient
from src.clients.photo_path_answers import Fingerprint
from src.domain.content_ref import ContentRef


SHA = 'ab' + '0' * 62
MTIME_NS = 1_700_000_000_123_456_789
KEY = 'source/source_root/a/edited.jpg'


def _client(entry: dict[str, Any]) -> PhotoPathClient:
    def handler(request: httpx.Request) -> httpx.Response:
        keys = json.loads(request.content)['keys']
        return httpx.Response(200, json={'results': [{'key': k} | entry for k in keys]})

    return PhotoPathClient('http://front', transport=httpx.MockTransport(handler))


def _entry(**extra: Any) -> dict[str, Any]:
    return {'size': 7, 'imohash': 'a' * 32, 'sha256': SHA} | extra


@pytest.mark.asyncio
async def test_the_mtime_ns_of_the_hashed_file_is_kept_on_the_content_ref() -> None:
    [got] = await _client(_entry(mtime_ns=MTIME_NS)).fingerprint([KEY])

    assert got == ContentRef(size=7, imohash='a' * 32, sha256=SHA, mtime_ns=MTIME_NS)
    assert isinstance(got, ContentRef)
    assert got.mtime_ns == MTIME_NS


@pytest.mark.asyncio
async def test_the_mtime_ns_is_kept_when_the_header_size_is_asked_for_too() -> None:
    client = _client(_entry(mtime_ns=MTIME_NS, width=15, height=23))

    [got] = await client.fingerprint([KEY], dimensions=True)

    assert isinstance(got, Fingerprint)
    assert (got.mtime_ns, got.width, got.height) == (MTIME_NS, 15, 23)


@pytest.mark.asyncio
async def test_an_answer_without_mtime_ns_is_a_content_ref_with_none() -> None:
    [got] = await _client(_entry()).fingerprint([KEY])

    assert isinstance(got, ContentRef)
    assert got.mtime_ns is None


def test_mtime_ns_does_not_change_how_a_content_ref_is_built_by_position() -> None:
    assert ContentRef(7, 'a' * 32, SHA) == ContentRef(7, 'a' * 32, SHA, mtime_ns=None)
    assert ContentRef.of_bytes(b'abc').mtime_ns is None
