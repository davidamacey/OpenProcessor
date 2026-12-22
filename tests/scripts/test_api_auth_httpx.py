"""A script's shared httpx client sends the person's key to the API and to no other address.

Benchmark scripts scrape the frame engine and the metrics ports with the client they made for the API; a key set as a
client default would go to those hosts too. ``api_auth_httpx.api_only`` is an httpx auth (httpx docs, "Custom
authentication schemes") that adds the header to a request of the API's origin only.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import httpx
import pytest

from scripts.lib import api_auth, api_auth_httpx


KEY = 'op_abcdefgh_' + 'c3' * 32
BEARER = f'Bearer {KEY}'
REPO = Path(__file__).resolve().parents[2]


def _client(base: str, seen: list[tuple[str, str | None]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get('authorization')))
        return httpx.Response(200, json={})

    args = argparse.Namespace(api_key=KEY, allow_insecure_http=False)
    return httpx.Client(
        auth=api_auth_httpx.api_only(base, args), transport=httpx.MockTransport(handler)
    )


def test_the_key_goes_to_the_api_origin_and_to_nothing_else() -> None:
    seen: list[tuple[str, str | None]] = []
    with _client('http://localhost:4603', seen) as client:
        client.get('http://localhost:4603/ready')
        client.get('http://localhost:4603/curation/projects')
        client.get('http://localhost:4600/v2/models/stats')  # model
        client.get('http://localhost:4602/metrics')  # its metrics port
        client.get('http://127.0.0.1:4603/ready')  # another name for this machine
        client.get('https://localhost:4603/ready')  # another scheme
        client.get('http://elsewhere.example/x')
    assert [auth for _url, auth in seen] == [BEARER, BEARER, None, None, None, None, None]


def test_a_default_port_is_the_same_origin() -> None:
    seen: list[tuple[str, str | None]] = []
    with _client('https://photos.example', seen) as client:
        client.get('https://photos.example:443/x')
        client.get('https://photos.example/y')
    assert [auth for _url, auth in seen] == [BEARER, BEARER]


def test_a_key_is_refused_for_a_lan_http_address_as_everywhere() -> None:
    args = argparse.Namespace(api_key=KEY, allow_insecure_http=False)
    with pytest.raises(api_auth.ApiKeyError):
        api_auth_httpx.api_only('http://192.168.1.20:4603', args)


def test_no_script_sets_the_key_as_a_default_of_a_client_that_also_reads_frame_engine_or_metrics() -> (
    None
):
    """``httpx.Client(headers=api_auth...)`` is for a client that only calls the API."""
    wide = re.compile(
        r'frame_engine_url|frame_engine_metrics_url|worker_metrics_url|frame_engine_metrics_url'
    )
    default_header = re.compile(r'httpx\.(?:Async)?Client\([^)]*?headers=api_auth\.', re.DOTALL)
    offenders = []
    for path in sorted((REPO / 'scripts').rglob('*.py')):
        text = path.read_text(encoding='utf-8')
        if wide.search(text) and default_header.search(text):
            offenders.append(path.relative_to(REPO).as_posix())
    assert not offenders, f'use auth=api_auth_httpx.api_only(...) in: {offenders}'
