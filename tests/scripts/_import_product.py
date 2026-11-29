"""A recorded product for the import scripts' tests: the three routes they call, no server, no database.

``GET /ingest/config`` serves the upload limits, ``POST /ingest/upload`` (multipart ``images``, the JSON list
``image_paths`` and ``source``; the answer is ``CurationBatchIngestResponse``: ``results`` hold ``status``,
``image_id`` and the client's ``source_identifier``, in no promised order) and the import batch route.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx

from scripts.bench._eval_api import HttpApi


class Product:
    """Ingest answers a content id and ``duplicate`` for equal bytes; every call is recorded."""

    def __init__(self, kind: str, *, max_images: int = 32, max_bytes: int = 50_000_000) -> None:
        self.kind = kind
        self.max_images, self.max_bytes = max_images, max_bytes
        self.ids: dict[str, str] = {}
        self.batches: list[list[dict[str, Any]]] = []
        self.uploads: list[list[str]] = []
        """The client identifiers of each upload call."""
        self.uploaded_bytes: dict[str, bytes] = {}
        self.refuse: set[str] = set()
        """Identifiers the product answers ``failed`` for."""
        self.fail_batches = False

    @staticmethod
    def ids_of(data: bytes) -> str:
        """The id this product gives a file with these bytes."""
        return hashlib.sha256(data).hexdigest()[:32]

    @property
    def ingested(self) -> list[str]:
        return [ident for call in self.uploads for ident in call]

    @property
    def sent(self) -> list[dict[str, Any]]:
        return [item for batch in self.batches for item in batch]

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/ingest/config'):
            return httpx.Response(
                200,
                json={
                    'upload': {
                        'enabled': True,
                        'direct': False,
                        'persists_bytes': True,
                        'accepted_extensions': ['.jpg'],
                        'max_images_per_request': self.max_images,
                        'max_bytes_per_request': self.max_bytes,
                    }
                },
            )
        if path.endswith('/ingest/upload'):
            return self._upload(request)
        assert path.endswith(f'/library/imports/{self.kind}/batch')
        body = json.loads(request.content)
        assert len(body['items']) <= 500
        if self.fail_batches:
            return httpx.Response(500)
        self.batches.append(body['items'])
        return httpx.Response(
            200,
            json={
                'written': len(body['items']),
                'unchanged': 0,
                'kept_person_change': 0,
                'refused': 0,
                'no_zone': 0,
                'refusals': [],
            },
        )

    def _upload(self, request: httpx.Request) -> httpx.Response:
        boundary = request.headers['content-type'].split('boundary=')[1].encode()
        fields: dict[str, bytes] = {}
        files: list[bytes] = []
        for part in request.content.split(b'--' + boundary)[1:-1]:
            head, _, rest = part.partition(b'\r\n\r\n')
            data = rest.removesuffix(b'\r\n')
            if b'filename=' in head:
                files.append(data)
            else:
                fields[head.split(b'name="')[1].split(b'"')[0].decode()] = data
        identifiers: list[str] = json.loads(fields['image_paths'])
        assert len(identifiers) == len(files) <= self.max_images
        assert sum(map(len, files)) <= self.max_bytes
        self.uploads.append(identifiers)
        results = []
        for ident, data in zip(identifiers, files, strict=True):
            digest = self.ids_of(data)
            if ident in self.refuse:
                status = 'failed'
            else:
                status = 'duplicate' if digest in self.ids else 'success'
                self.ids.setdefault(digest, digest)
                self.uploaded_bytes[ident] = data
            results.append(
                {
                    'status': status,
                    'image_id': '' if status == 'failed' else digest,
                    'image_path': f'/store/{digest}',
                    'source_identifier': ident,
                    'error': 'unsupported' if status == 'failed' else None,
                    'error_kind': 'unsupported_type' if status == 'failed' else None,
                }
            )
        failed = sum(r['status'] == 'failed' for r in results)
        return httpx.Response(
            200,
            json={
                'status': 'success' if not failed else 'partial',
                'summary': {'successful': len(results) - failed, 'failed': failed},
                'results': results[::-1],  # no promised order: the script must match by identifier
            },
        )

    def factory(self, base: str, project: str, timeout: float) -> HttpApi:
        return HttpApi(base, project, timeout, transport=httpx.MockTransport(self.handler))
