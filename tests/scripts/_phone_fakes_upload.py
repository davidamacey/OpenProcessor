"""Stand-ins for tusd (the IETF draft requests), tuspy and the backup routes, for the upload rows (lane EK16)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, cast

import httpx

from scripts.bench._phone_upload import CutError
from tests.scripts._phone_fakes_library import FakeLibrary


if TYPE_CHECKING:
    from collections.abc import Iterable


class FakeTusd(httpx.BaseTransport):
    """The draft's creation, offset and append requests; a body that raises ``CutError`` keeps the bytes that arrived."""

    def __init__(self, *, refuse_creation: int | None = None) -> None:
        self.data = bytearray()
        self.length = 0
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.refuse_creation = refuse_creation
        self.finished = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        headers = {k.lower(): v for k, v in request.headers.items()}
        self.requests.append((request.method, headers))
        if request.method == 'POST' and self.refuse_creation:
            return httpx.Response(
                self.refuse_creation, json={'detail': {'error': 'quota_exceeded'}}
            )
        if request.method == 'HEAD':
            return httpx.Response(204, headers={'Upload-Offset': str(len(self.data))})
        offset = int(headers.get('upload-offset', '0'))
        if offset != len(self.data):
            return httpx.Response(409)
        try:
            for block in cast('Iterable[bytes]', request.stream):
                self.data += block
        except CutError:
            raise
        complete = (
            headers.get('upload-complete') == '?1' or headers.get('upload-incomplete') == '?0'
        )
        if request.method == 'POST':
            self.length = int(headers['upload-length'])
            return httpx.Response(
                201, headers={'Location': '/phone/v1/uploads/abc', **self.final(complete)}
            )
        return httpx.Response(204, headers=self.final(complete))

    def final(self, complete: bool) -> dict[str, str]:
        done = complete and len(self.data) == self.length
        self.finished |= done
        return {'OP-Image-Id': 'id1', 'OP-Result': 'accepted'} if done else {}


class FakeTusUploader:
    def __init__(self, client: FakeTusClient, path: str, url: str | None) -> None:
        self.client, self.path, self.url = client, path, url
        self.request: Any = None

    def upload(self, stop_at: int | None = None) -> None:
        self.client.calls.append(('upload', stop_at, self.url))
        if self.client.fail_with:
            raise self.client.fail_with
        self.url = self.url or 'http://t/phone/v1/uploads/xyz'
        self.request = type(
            'R',
            (),
            {
                'status_code': 204,
                'response_headers': {'OP-Image-Id': 'id1', 'OP-Result': 'accepted'},
            },
        )()


class FakeTusError(Exception):
    def __init__(self, status_code: int, response_content: str) -> None:
        super().__init__(response_content)
        self.status_code, self.response_content = status_code, response_content


class FakeTusClient:
    def __init__(self, url: str, headers: Any) -> None:
        self.url, self.headers = url, dict(headers)
        self.calls: list[tuple[str, Any, Any]] = []
        self.metadata: list[dict[str, str]] = []
        self.fail_with: Exception | None = None

    def uploader(
        self, path: str, chunk_size: int, metadata: dict[str, str], url: str | None = None
    ) -> FakeTusUploader:
        self.metadata.append(metadata)
        self.calls.append(('uploader', None, url))
        return FakeTusUploader(self, path, url)


class FakeBackup(FakeLibrary):
    """The backup, config and content routes of a library that stores what a phone uploads."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.stored: dict[str, str] = {}  # image id to SHA-256
        self.config: dict[str, Any] = {}
        self.absent_forever: set[str] = set()
        self.processing_rounds = 0  # verify rounds that answer `processing` for a stored file first
        self.recheck_after_s: int | None = 10
        self.verify_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix('/curation/projects/p/library')
        body = json.loads(request.content) if request.content else {}
        if path == '/timeline/buckets':
            n = len(self.visible()) + len(self.stored)
            return httpx.Response(200, json={'buckets': [], 'undated_count': 0, 'total': n})
        if path == '/phone/backup/verify':
            self.verify_calls += 1
            slow = self.verify_calls <= self.processing_rounds
            items = [{'ref': i['ref'], 'status': self.verdict(i, held=slow)} for i in body['items']]
            waiting = any(i['status'] == 'processing' for i in items)
            return httpx.Response(
                200,
                json={'items': items, 'recheck_after_s': self.recheck_after_s if waiting else None},
            )
        if path == '/phone/backup/check':
            held = [
                {'ref': i['ref'], 'status': 'present' if i['image_id'] in self.stored else 'absent'}
                for i in body['items']
            ]
            return httpx.Response(200, json={'items': held})
        if m := re.fullmatch(r'/photos/by_content/(.+)', path):
            return httpx.Response(
                200, json={'image_id': m.group(1), 'present': m.group(1) in self.stored}
            )
        if path == '/phone/config':
            return httpx.Response(200, json=self.config)
        return super().handler(request)

    def verdict(self, item: dict[str, Any], *, held: bool = False) -> str:
        if item['image_id'] not in self.stored:
            return 'missing'
        if held:
            return 'processing'
        return 'kept' if self.stored[item['image_id']] == item['sha256'] else 'different'
