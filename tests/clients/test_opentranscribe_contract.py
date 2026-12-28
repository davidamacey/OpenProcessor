"""The stand-in OpenTranscribe refuses a call that is not in the list OpenTranscribe promises to other applications."""

from __future__ import annotations

import uuid
from typing import Any

import httpx
import pytest
from clients._fake_opentranscribe import FakeOpenTranscribe
from clients._opentranscribe_contract import breach


FILE = f'/api/files/{uuid.UUID(int=7)}'


def request(method: str, path: str, **kwargs: Any) -> httpx.Request:
    return httpx.Request(method, f'http://ot.test{path}', **kwargs)


@pytest.mark.parametrize(
    'asked',
    [
        request('GET', f'{FILE}/info'),  # removed on 2026-12-18 while this client still polled it
        request('GET', '/api/files'),
        request('GET', FILE, params={'segment_limit': 1, 'include': 'speakers'}),
        request('POST', '/api/files/prepare', json={'filename': 'a.m4a', 'skip_summary': True}),
        request('POST', '/api/auth/token', data={'username': 'a', 'password': 'b', 'scope': 'x'}),
        request('POST', '/api/files', files={'file': b'a', 'thumbnail': b'b'}),
    ],
    ids=['removed-route', 'list', 'query', 'json-field', 'form-field', 'multipart-field'],
)
def test_a_call_outside_the_promised_ones_fails(asked: httpx.Request) -> None:
    assert breach(asked) is not None
    with (
        pytest.raises(AssertionError, match='promise'),
        httpx.Client(transport=FakeOpenTranscribe().transport()) as client,
    ):
        client.send(asked)


def test_a_promised_call_passes() -> None:
    assert breach(request('GET', FILE, params={'segment_limit': 1})) is None
    assert breach(request('POST', '/api/files', files={'file': b'a'})) is None
    assert breach(request('DELETE', f'{FILE}/purge')) is None
