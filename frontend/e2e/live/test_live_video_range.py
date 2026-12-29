"""Live tier (read-only): the bytes of a library video come through Cropwright's nginx with correct byte ranges.

The API answers a video file route with an empty body and `X-Accel-Redirect`, and nginx sends the file from its
read-only mount (`frontend/nginx.conf`). Through the app origin that must look like any ranged file: `206` with the
right `Content-Range`, exactly the bytes asked for, no `X-Accel-Redirect` left in the answer, and the internal
locations unreachable for a client. Plain GETs, so it runs in the read-only tier.

    OP_CROPWRIGHT_LIVE_URL=http://localhost:5184 npm run test:live -- -k video_range
"""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Any

import pytest
from conftest import _auth_headers, api_get
from fixtures.busy_reads import urlopen_waiting


TIMEOUT_S = 30
HEAD_BYTES = 1024


def _get(url: str, **headers: str) -> tuple[int, Any, bytes]:
    request = urllib.request.Request(url, headers={**_auth_headers(), **headers})
    try:
        with urlopen_waiting(request, timeout=TIMEOUT_S) as answer:
            return answer.status, answer.headers, answer.read()
    except urllib.error.HTTPError as refusal:
        return refusal.code, refusal.headers, refusal.read()


def _first_video_url(live_url: str, live_library: dict[str, Any]) -> str:
    videos = api_get(live_url, live_library, '/library/videos?limit=1')['videos']
    if not videos:
        pytest.skip(f'project {live_library["slug"]} has no video')
    return f'{live_url}{live_library["prefix"]}/library/videos/{videos[0]["image_id"]}/file'


def test_a_range_of_a_video_is_exact_and_carries_no_redirect_header(
    live_url: str, live_library: dict[str, Any]
) -> None:
    url = _first_video_url(live_url, live_library)
    status, headers, body = _get(url, Range=f'bytes=0-{HEAD_BYTES - 1}')
    assert status == 206, (status, body[:200])
    total = int(headers['Content-Range'].rsplit('/', 1)[1])
    assert headers['Content-Range'] == f'bytes 0-{HEAD_BYTES - 1}/{total}'
    assert len(body) == HEAD_BYTES
    assert headers['Accept-Ranges'] == 'bytes'
    assert headers['Content-Type'].startswith('video/')
    assert headers['X-Accel-Redirect'] is None

    middle = total // 2
    status, headers, part = _get(url, Range=f'bytes={middle}-{middle + 99}')
    assert (status, len(part)) == (206, 100)
    assert headers['Content-Range'] == f'bytes {middle}-{middle + 99}/{total}'
    status, _headers, tail = _get(url, Range='bytes=-50')
    assert (status, len(tail)) == (206, 50)


def test_a_range_past_the_end_is_416_and_several_ranges_are_never_multipart(
    live_url: str, live_library: dict[str, Any]
) -> None:
    url = _first_video_url(live_url, live_library)
    _status, headers, _body = _get(url, Range='bytes=0-0')
    total = int(headers['Content-Range'].rsplit('/', 1)[1])
    assert _get(url, Range=f'bytes={total}-')[0] == 416
    status, headers, _body = _get(url, Range='bytes=0-9,20-29')
    assert status in (200, 206)
    assert 'multipart' not in headers['Content-Type']


def test_the_internal_locations_are_not_reachable_for_a_client(live_url: str) -> None:
    for path in ('/_op_store/projects/1/x.mp4', '/_op_source/x.mp4', '/_op_store/', '/_op_source/'):
        assert _get(f'{live_url}{path}')[0] == 404, path
