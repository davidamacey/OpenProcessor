"""Stub data for the public link page (`/s`), shaped like the wire models' examples
(`contracts/openapi/library_models.json`, through `library_model`). `serve_link(stub)` serves every
visitor route of chapter 15 (`{V}` = `/curation/s`) for one link and returns a `LinkSite` the test
reads and changes: what the page asked, the key it posted, the names it saved and the files it sent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from fixtures.contract import fill
from fixtures.wire import library_model
from harness.constants import TRANSPARENT_GIF


__all__ = ['KEY', 'LINK_ID', 'LinkSite', 'serve_link']

KEY = 'example-link-key-0000000000000000000000000'
LINK_ID = 'c4d9e2b7-1a65-4f30-b8e2-3d7a5c9f0b14'
ZIP_ID = '5b7d9f13-2c4e-4a68-8b0d-1e3f5a7c9d24'
V = '/curation/s'
CORRECT_PASSWORD = 'an example passphrase'


def photo(n: int) -> dict[str, Any]:
    """Photo `n` of the link, its four picture addresses under the link's own routes."""
    image_id = f'p{n}'
    base = f'{V}/{LINK_ID}/photos/{image_id}'
    return {
        'image_id': image_id,
        'width': 4000 if n % 2 else 3000,
        'height': 3000 if n % 2 else 4000,
        'thumbnail_url': f'{base}/thumbnail',
        'preview_url': f'{base}/preview',
        'full_url': f'{base}/full',
        'download_url': f'{base}/download',
        'taken': f'2019-06-{n + 1:02d}T10:15:00',
        'added_by': None,
        'can_remove': False,
    }


@dataclass
class LinkSite:
    view: dict[str, Any]
    photos: list[dict[str, Any]]
    needs_password: bool = False
    # Answers of the open: None for the gate, else (status, served sentence).
    open_refusal: tuple[int, str] | None = None
    # The visit's cookie is gone: the read of the link answers this.
    cookie_gone: tuple[int, str] | None = None
    open_bodies: list[Any] = field(default_factory=list)
    passwords: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    uploaded: list[str] = field(default_factory=list)
    refuse_uploads_from: int | None = None
    zip_polls: int = 0
    requests: list[str] = field(default_factory=list)


def _gate(site: LinkSite, *, open_: bool) -> dict[str, Any]:
    return library_model(
        'LinkGate',
        link_id=LINK_ID,
        needs_password=site.needs_password and not open_,
        title=site.view['title'] if (open_ or not site.needs_password) else None,
    )


def serve_link(
    stub: Any,
    *,
    needs_password: bool = False,
    allow_upload: bool = False,
    allow_download: bool = True,
    guest_name: str | None = None,
    n_photos: int = 5,
    **view: Any,
) -> LinkSite:
    photos = [photo(n) for n in range(n_photos)]
    site = LinkSite(
        view=library_model(
            'LinkView',
            link_id=LINK_ID,
            allow_upload=allow_upload,
            allow_download=allow_download,
            can_zip=allow_download,
            guest_name=guest_name,
            n_photos=n_photos,
            **view,
        ),
        photos=photos,
        needs_password=needs_password,
    )
    stub.page.on('request', lambda r: site.requests.append(r.url))

    def refusal(status: int, text: str) -> tuple[int, dict[str, str]]:
        return status, {'detail': text}

    def open_link(request: Any, _m: Any) -> Any:
        site.open_bodies.append(request.post_data_json)
        if site.open_refusal:
            return refusal(*site.open_refusal)
        return _gate(site, open_=False)

    def password(request: Any, _m: Any) -> Any:
        given = request.post_data_json['password']
        site.passwords.append(given)
        if given != CORRECT_PASSWORD:
            return refusal(401, 'That password is not right.')
        site.needs_password = False
        return _gate(site, open_=True)

    def me(request: Any, _m: Any) -> Any:
        name = request.post_data_json['name']
        site.names.append(name)
        site.view['guest_name'] = name
        return _gate(site, open_=True)

    def read_view(_request: Any, _m: Any) -> Any:
        if site.cookie_gone:
            return refusal(*site.cookie_gone)
        return site.view

    def read_photos(_request: Any, _m: Any) -> Any:
        return library_model(
            'SharedPhotos',
            photos=site.photos,
            total=len(site.photos),
            next_cursor=None,
            total_capped=False,
            total_unknown=False,
        )

    def read_photo(_request: Any, m: Any) -> Any:
        base = next(p for p in site.photos if p['image_id'] == m.group(1))
        return library_model(
            'SharedPhotoDetail',
            **base,
            place='Lisbon, Portugal',
            position=[38.72, -9.14],
            camera='Canon EOS R6',
            lens=None,
            exposure='1/250 s, f/8, ISO 100',
            file_name=None,
            people=[],
            can_download=site.view['allow_download'],
            can_comment=False,
        )

    def start_zip(_request: Any, _m: Any) -> Any:
        return 202, fill(
            'JobRefWire', kind='share_zip', kind_label='Zip', id=ZIP_ID, label='Zip of the link'
        )

    def read_zip(_request: Any, _m: Any) -> Any:
        site.zip_polls += 1
        if site.zip_polls < 2:
            return library_model(
                'ShareZip',
                export_id=ZIP_ID,
                state='running',
                state_label='Making the zip',
                n_photos=len(site.photos),
                progress_photos=1,
                size_bytes=None,
                expires_at=None,
                file_url=None,
                sentence='The zip is being made.',
            )
        return library_model(
            'ShareZip',
            export_id=ZIP_ID,
            state='completed',
            state_label='Ready',
            n_photos=len(site.photos),
            progress_photos=len(site.photos),
            file_url=f'{V}/{LINK_ID}/zip/{ZIP_ID}/file',
        )

    def upload(request: Any, _m: Any) -> Any:
        body = request.post_data_buffer or b''
        match = re.search(rb'filename="([^"]+)"', body)
        name = match.group(1).decode() if match else 'unnamed'
        site.uploaded.append(name)
        if site.refuse_uploads_from is not None and len(site.uploaded) > site.refuse_uploads_from:
            return refusal(413, 'This link takes no more photos.')
        status = 'failed' if name.endswith('.exe') else 'success'
        return {
            'status': 'success' if status == 'success' else 'error',
            'summary': {},
            'results': [
                {
                    'status': status,
                    'image_id': '' if status == 'failed' else 'new',
                    'image_path': name,
                    'imohash': '',
                    'n_crops': 0,
                    'n_regions': 0,
                    'error': "'.exe' is not an accepted extension (.jpg, .png, .heic)"
                    if status == 'failed'
                    else None,
                    'error_kind': 'unsupported_type' if status == 'failed' else None,
                }
            ],
        }

    def picture(_request: Any, _m: Any) -> Any:
        return 200, TRANSPARENT_GIF, 'image/gif'

    def zip_file(_request: Any, _m: Any) -> Any:
        return 200, b'PK\x05\x06' + bytes(18), 'application/zip'

    stub.on('POST', rf'{V}/open$', open_link)
    stub.on('POST', rf'{V}/[^/]+/password$', password)
    stub.on('PUT', rf'{V}/[^/]+/me$', me)
    stub.on('GET', rf'{V}/[^/]+$', read_view)
    stub.on('GET', rf'{V}/[^/]+/photos$', read_photos)
    stub.on('GET', rf'{V}/[^/]+/photos/([^/]+)$', read_photo)
    stub.on('GET', rf'{V}/[^/]+/photos/[^/]+/(thumbnail|preview|full)$', picture)
    stub.on('POST', rf'{V}/[^/]+/zip$', start_zip)
    stub.on('GET', rf'{V}/[^/]+/zip/[^/]+$', read_zip)
    stub.on('GET', rf'{V}/[^/]+/zip/[^/]+/file$', zip_file)
    stub.on('POST', rf'{V}/[^/]+/upload$', upload)
    return site


def retry_after(stub: Any, seconds: int) -> None:
    """Answer the next password posts with a `Retry-After` header too (the stub's own fulfil has no
    header slot, so this route sits in front of it)."""

    def handle(route: Any) -> None:
        route.fulfill(
            status=429,
            headers={'Retry-After': str(seconds)},
            content_type='application/json',
            body=json.dumps(
                {'detail': 'Too many wrong passwords. Wait a while before you try again.'}
            ),
        )

    stub.page.route(re.compile(rf'{V}/[^/]+/password$'), handle)
