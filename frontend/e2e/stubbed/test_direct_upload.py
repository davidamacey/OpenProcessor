"""With the served `upload.direct` true, the Ingest page sends photos to the bucket, not to the API.

- every file goes to the bucket address as a presigned POST and `/ingest/upload` is never called
- the sign request names each file's size and type, the finish request carries no key but each photo's own name
- the person sees the same panel and results table as with today's upload; a file the finish
  answer rejects is a failed row
- a bucket that refuses the request (no CORS rule) shows the failed row with that sentence

Set OP_E2E_SHOT_DIR=<dir> to save full-page screenshots at 1440 and 430 px.
"""

from __future__ import annotations

import json
from pathlib import Path

from fixtures.contract import fill
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from test_ingest import DEFAULT_POLICY, FIXTURES, _base_ingest_stubs


BUCKET = 'https://bucket.example'
UPLOAD_ID = 'a' * 32
CORS_HEADERS = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'POST, PUT, OPTIONS',
    'access-control-allow-headers': '*',
    'access-control-expose-headers': 'ETag',
}
DIRECT_CONFIG = {
    'upload': {
        'enabled': True,
        'max_images_per_request': 128,
        'max_bytes_per_request': 268435456,
        'accepted_extensions': ['.jpg', '.jpeg', '.png'],
        'persists_bytes': True,
        'direct': True,
    },
    'batch': {'enabled': True, 'max_items': 256, 'source_roots': []},
    'region_drain': {'poll_interval_s': 10, 'stable_polls': 3},
    'detector': None,
    'policy': DEFAULT_POLICY,
}


def _key(index: int) -> str:
    return f'incoming/default/{UPLOAD_ID}/{index}.jpg'


def _serve_direct(stub, *, reject: str | None = None) -> dict[str, list]:
    """Stub the sign and finish routes; `reject` names a file the finish answer refuses."""
    seen: dict[str, list] = {'sign': [], 'finish': []}

    def sign(request, _match):
        files = request.post_data_json['files']
        seen['sign'].append(files)
        return fill(
            'DirectUploadSignResponse',
            upload_id=UPLOAD_ID,
            files=[
                fill(
                    'DirectUploadPostFile',
                    index=i,
                    key=_key(i),
                    post={'url': f'{BUCKET}/incoming', 'fields': {'key': _key(i), 'policy': 'p'}},
                )
                for i, _ in enumerate(files)
            ],
        )

    def finish(request, _match):
        files = request.post_data_json['files']
        seen['finish'].append(files)
        names = {f['index']: f['name'] for f in files}
        identifiers = {f['index']: f['identifier'] for f in files}
        rejected = [
            fill('DirectUploadRejected', index=i, name=n, error='too_large')
            for i, n in names.items()
            if n == reject
        ]
        results = [
            fill(
                'IngestImageResponse',
                status='success',
                image_id=f'img-{i}',
                image_path=f'/store/{i}.jpg',
                n_crops=2,
                source_identifier=identifiers[i],
            )
            for i, n in names.items()
            if n != reject
        ]
        return fill(
            'DirectUploadFinishResponse',
            ingest=fill(
                'CurationBatchIngestResponse',
                status='success',
                summary=fill('BatchIngestSummaryResponse', successful=len(results)),
                results=results,
            ),
            rejected=rejected,
        )

    stub.on('POST', r'/uploads/direct$', sign)
    stub.on('POST', rf'/uploads/direct/{UPLOAD_ID}/finish$', finish)
    return seen


def _start_upload(page, app_url) -> None:
    page.goto(f'{app_url}/p/default/ingest')
    page.wait_for_selector('h1:has-text("Ingest")')
    page.locator('input[type=file]').nth(1).set_input_files(str(Path(FIXTURES)))
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()


def _direct_stubs(stub, **kwargs) -> dict[str, list]:
    _base_ingest_stubs(stub)
    stub.on('GET', r'/ingest/config(\?|$)', DIRECT_CONFIG)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    return _serve_direct(stub, **kwargs)


def test_direct_upload_sends_to_the_bucket_and_never_to_the_api(stub, page, app_url):
    seen = _direct_stubs(stub, reject='b.jpg')
    bucket_requests: list[tuple[str, str]] = []

    def bucket(route, request):
        bucket_requests.append((request.method, request.url))
        route.fulfill(status=204, headers=CORS_HEADERS)

    page.route(f'{BUCKET}/**', bucket)

    _start_upload(page, app_url)
    page.wait_for_selector('text=Failed (1)', timeout=ACTION_TIMEOUT_MS)

    posts = [r for r in bucket_requests if r[0] == 'POST']
    assert len(posts) == 3
    assert all(url == f'{BUCKET}/incoming' for _, url in posts)
    assert not [c for c in stub.calls if '/ingest/upload' in c[1]]
    assert len(seen['sign']) == 1
    assert sorted(f['name'] for f in seen['sign'][0]) == ['a.jpg', 'a.jpg', 'b.jpg']
    assert all(f['size'] > 0 and f['content_type'] for f in seen['sign'][0])
    finish_files = seen['finish'][0]
    assert len(finish_files) == 3
    assert all(
        set(f) == {'index', 'name', 'identifier', 'multipart_id', 'parts'} for f in finish_files
    )
    assert all(f['identifier'].endswith(f['name']) for f in finish_files)
    body = page.locator('body').inner_text()
    assert 'larger than this deployment' in body
    shot(page, 'direct-upload-done', widths=(1440, 430), height=1400)


def test_direct_upload_names_a_bucket_that_refuses_the_request(stub, page, app_url):
    _direct_stubs(stub)
    page.route(f'{BUCKET}/**', lambda route, _request: route.abort())

    _start_upload(page, app_url)
    page.wait_for_selector('text=Failed (3)', timeout=60_000)

    expect(page.locator('body')).to_contain_text(
        'the storage bucket refused the upload (CORS)', timeout=ACTION_TIMEOUT_MS
    )
    assert not [c for c in stub.calls if '/ingest/upload' in c[1]]
    assert json.dumps(stub.calls).count('/finish') == 0
    shot(page, 'direct-upload-refused', widths=(1440, 430), height=1400)
