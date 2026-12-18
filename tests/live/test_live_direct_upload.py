"""Live: direct upload into the product's bucket store (lane BK10b).

Needs both S3 overlays (``docker/test/README.md``, "The S3 overlay") and ``OP_UPLOAD_DIRECT=true``
with a public S3 address the test host can reach (``OP_STORAGE_S3_PUBLIC_ENDPOINT``); the module is
marked ``live_direct`` and run by tier ``py-live-s3``, whose stack guarantees both; each test asserts that the
stack serves direct upload (``upload.direct`` of ``GET /ingest/config``) instead of skipping.

The upload tool (``scripts/curation/ingest_upload.py``) sends three generated pictures and one
generated 70 MiB PNG (above the 64 MiB a single POST takes, so it goes up as a multipart upload)
straight to the bucket and finishes. Nothing fails; ``incoming/<slug>/`` is empty afterwards; every
original is in the project's prefix; the Rust front counted no upload (its ``/ingest/upload`` never
saw a body). A last test proves that the server refuses a POST of more bytes than its signed size.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from PIL import Image

from scripts.curation.ingest_upload import UploadConfig, UploadRunner

from ._bucket import STORE_BUCKET, project_prefix, store_client
from ._ingest_support import ingest_project, picture
from ._s3_support import keys_under
from ._scale import exec_json
from .conftest import API_URL, live_sign_in_headers
from .test_live_bucket_store import _original_key


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.live

# 5000 x 5000 noise: about 75 MB of PNG, above the 64 MiB a presigned POST takes.
BIG_SIDE = 5000
UPLOADS_TOTAL = re.compile(r'^uploads_total\{[^}]*\}\s+([0-9.e+]+)', re.MULTILINE)


def _big_png() -> bytes:
    """Random pixels do not compress, so the PNG is as large as the picture (stored, not deflated)."""
    image = Image.frombytes('RGB', (BIG_SIDE, BIG_SIDE), os.urandom(BIG_SIDE * BIG_SIDE * 3))
    out = io.BytesIO()
    image.save(out, format='PNG', compress_level=0)
    return out.getvalue()


FRONT_METRICS_FROM_API = (
    'import json, urllib.request; '
    "print(json.dumps(urllib.request.urlopen('http://front:8001/metrics/front', timeout=30)"
    '.read().decode()))'
)


def _front_uploads() -> float:
    """Uploads the Rust front counted (``/ingest/upload`` bodies it received). Its series are on
    its internal listener, which is never published: the ``api`` container reads them."""
    text: str = exec_json(FRONT_METRICS_FROM_API)
    return sum(float(match.group(1)) for match in UPLOADS_TOTAL.finditer(text))


DIRECT_OFF = (
    'the stack does not serve direct upload: the py-live-s3 tier starts it with OP_UPLOAD_DIRECT=true '
    'and a public S3 address (docker/test/README.md, "The S3 overlay")'
)


def _direct_is_served(api: Any, prefix: str) -> bool:
    config = api.get(f'{prefix}/ingest/config')
    assert config.status_code == 200, config.text
    return bool(config.json()['upload']['direct'])


def test_photos_go_straight_to_the_bucket_and_are_ingested(api: Any, tmp_path: Path) -> None:
    client = store_client()
    pictures = {f'p{i}.jpg': picture((30 + 8 * i, 120, 90), size=(800, 600)) for i in range(3)}
    files = {**pictures, 'big.png': _big_png()}
    paths = []
    for name, data in files.items():
        path = tmp_path / name
        path.write_bytes(data)
        paths.append(path)

    with ingest_project(api, 'direct') as project:
        assert _direct_is_served(api, project.prefix), DIRECT_OFF
        slug, prefix = project.slug, project_prefix(project.slug)
        uploads_before = _front_uploads()
        # The sign-in goes to the API only, as the CLI sends it: a presigned store request that also
        # carries the API's Authorization header is refused by the S3 server (400).
        cfg = UploadConfig(
            api_base=f'{API_URL}{project.prefix}',
            path_lookup=False,
            direct=True,
            batch_size=4,
            api_headers=dict(live_sign_in_headers()),
        )

        async def go() -> Any:
            async with httpx.AsyncClient() as http:
                return await UploadRunner(cfg, http).run(paths)

        counts = asyncio.run(go())

        assert counts.failed == 0, counts
        assert counts.successful == len(files), counts
        assert _front_uploads() == uploads_before, 'a body reached /ingest/upload'
        assert not keys_under(client, STORE_BUCKET, f'incoming/{slug}/'), 'the finish left objects'
        originals = keys_under(client, STORE_BUCKET, f'{prefix}originals/')
        assert originals == {_original_key(prefix, data) for data in files.values()}
        # each photo keeps the name the tool sent, as the classic upload does, never the bucket key
        stored = sorted(row['source_identifier'] for row in project.photo_rows())
        assert stored == sorted(str(path) for path in paths), stored


def test_the_server_refuses_a_post_of_more_bytes_than_was_signed(api: Any) -> None:
    client = store_client()
    with ingest_project(api, 'directcap') as project:
        assert _direct_is_served(api, project.prefix), DIRECT_OFF
        signed = api.post(
            f'{project.prefix}/uploads/direct',
            json={'files': [{'name': 'x.jpg', 'size': 100, 'content_type': 'image/jpeg'}]},
        )
        assert signed.status_code == 200, signed.text
        entry = signed.json()['files'][0]
        post = entry['post']
        too_big = httpx.post(
            post['url'],
            data=post['fields'],
            files={'file': ('x.jpg', b'x' * 101, 'image/jpeg')},
            timeout=30.0,
        )
        assert 400 <= too_big.status_code < 500, (too_big.status_code, too_big.text[:200])
        assert not keys_under(client, STORE_BUCKET, entry['key']), 'an oversize body was stored'
