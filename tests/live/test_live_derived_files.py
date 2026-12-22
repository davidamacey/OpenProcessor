"""Live: the engine writes the derived files, and Python only names and sends them.

Photos are uploaded to a project of their own. The engine writes each photo's grid thumbnail and the
plain crop of each detected object at ingest, so listing the crops, which only computes names,
writes nothing. A crop thumbnail at a size is made once by the engine on the first fetch and then
served from the store. The harness's stub engine keeps no count of its calls, so the store is the
witness: a render on a miss always writes a file, so a pass that adds no file and touches none made
no engine call. A crop whose file was removed is rendered again on the next fetch, and a project
delete leaves nothing under the project's folder of the store. The store is the harness folder or,
with both S3 overlays, the store bucket (``_bucket``): the same checks read either.

``VERIFY_DERIVED_PHOTOS`` sets how many photos are uploaded (default 24; the gate runs 2,000).
"""

from __future__ import annotations

import contextlib
import os
import re
from typing import TYPE_CHECKING, Any

import pytest

from . import _compose
from ._bucket import STORE_BUCKET, overlays_named, project_prefix, store_client
from ._ingest_support import ingest_project, picture
from .conftest import VERIFY_DATA_DIR, all_crops, wait_until


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

STORE = VERIFY_DATA_DIR / 'store'
STORE_IN_ENGINE = '/verify-data/store'
DERIVED = 'derived/'
PHOTOS = int(os.environ.get('VERIFY_DERIVED_PHOTOS', '24'))
BATCH = 50
SIZE = 32
PHOTO_SIZE = (640, 480)
VARIANT = re.compile(r'^[0-9a-f]{16}_[0-9a-f]{8}\.jpg$')


def _colour(i: int) -> tuple[int, int, int]:
    # Steps of 8: one level of difference encodes to the same JPEG at quality 90.
    return (30 + 8 * (i % 25), 30 + 8 * (i // 25 % 25), 30 + 8 * (i // 625))


# Content dedup refuses a repeated picture, so every photo of the run needs its own bytes.
assert max(_colour(PHOTOS - 1)) <= 255, 'PHOTOS exceeds the color range'
assert len({picture(_colour(i), size=PHOTO_SIZE) for i in range(PHOTOS)}) == PHOTOS, (
    'PHOTOS exceeds the distinct encoded pictures'
)


class _ProjectFiles:
    """A project's files where the store keeps them: ``projects/<key>/`` of the harness folder, or of
    the store bucket when the stack carries both S3 overlays."""

    def __init__(self, slug: str) -> None:
        self.prefix = project_prefix(slug)
        self.bucket = overlays_named()

    def files(self, under: str = '') -> dict[str, str]:
        """Every file under ``under`` (relative to the project's folder, ``''`` for all of it), named
        relative to it, with a stamp that changes when the file is written again: the modification
        time in nanoseconds, or an object's last-modified time and ETag."""
        if self.bucket:
            start = f'{self.prefix}{under}'
            pages = store_client().get_paginator('list_objects_v2')
            return {
                o['Key'].removeprefix(start): f'{o["LastModified"].isoformat()} {o["ETag"]}'
                for page in pages.paginate(Bucket=STORE_BUCKET, Prefix=start)
                for o in page.get('Contents', ())
            }
        folder = STORE / self.prefix / under
        if not folder.is_dir():
            return {}
        found: dict[str, str] = {}
        for p in folder.rglob('*'):
            # the engine may remove a file between the listing and the stat: it is not there any more
            with contextlib.suppress(FileNotFoundError):
                if p.is_file():
                    found[p.relative_to(folder).as_posix()] = str(p.stat().st_mtime_ns)
        return found

    def remove(self, under: str) -> None:
        """Delete every file under ``under``, as the store's owner would."""
        if self.bucket:
            client = store_client()
            for key in self.files(under):
                client.delete_object(Bucket=STORE_BUCKET, Key=f'{self.prefix}{under}{key}')
            return
        # the engine's own user owns the files, so the engine container removes them
        _compose.compose(
            'exec', '-T', 'frame-engine', 'rm', '-rf', f'{STORE_IN_ENGINE}/{self.prefix}{under}'
        )


def _upload(api: Any, prefix: str, count: int) -> None:
    for start in range(0, count, BATCH):
        files = [
            ('images', (f'p{i}.jpg', picture(_colour(i), size=PHOTO_SIZE), 'image/jpeg'))
            for i in range(start, min(start + BATCH, count))
        ]
        response = api.post(f'{prefix}/ingest/upload', files=files)
        assert response.status_code == 200, response.text
        assert response.json()['summary']['successful'] == len(files), response.text


def _fetch_thumbnails(api: Any, prefix: str, crops: list[dict[str, Any]]) -> None:
    for crop in crops:
        response = api.get(f'{prefix}/crops/{crop["id"]}/thumbnail', params={'size': SIZE})
        assert response.status_code == 200, (crop['id'], response.text[:200])
        assert response.headers['content-type'] == 'image/jpeg'
        assert response.content[:2] == b'\xff\xd8'


@pytest.fixture
def uploaded(api: Any) -> Iterator[tuple[str, _ProjectFiles]]:
    """A project with ``PHOTOS`` photos ingested: its API prefix and its files in the store."""
    with ingest_project(api, 'derived') as project:
        _upload(api, project.prefix, PHOTOS)
        store = _ProjectFiles(project.slug)
        assert store.files('originals/'), 'the upload kept no original in the project folder'
        yield project.prefix, store
    assert wait_until(lambda: not store.files(), timeout=240), 'the project delete left files'


def test_listing_crops_makes_no_engine_call_and_a_thumbnail_is_made_once(
    api: Any, uploaded: tuple[str, _ProjectFiles]
) -> None:
    prefix, store = uploaded
    written = store.files(DERIVED)
    assert sum(name.endswith('/grid_360.jpg') for name in written) == PHOTOS
    assert any(name.startswith('crops/') for name in written)

    crops = all_crops(api, prefix)
    assert len(crops) >= PHOTOS
    assert store.files(DERIVED) == written, 'listing the crops wrote or touched a derived file'

    _fetch_thumbnails(api, prefix, crops)
    made = store.files(DERIVED)
    new = {name: stamp for name, stamp in made.items() if name not in written}
    assert new, 'the first fetch at a size made no file'
    assert all(name.startswith('crops/') and VARIANT.match(name.rsplit('/', 1)[1]) for name in new)
    assert {n: made[n] for n in written} == written, 'a fetch rewrote a file that was there'

    _fetch_thumbnails(api, prefix, crops)
    assert store.files(DERIVED) == made, 'the second fetch at the same size asked the engine again'


def test_a_removed_crop_is_rendered_again_on_the_next_fetch(
    api: Any, uploaded: tuple[str, _ProjectFiles]
) -> None:
    prefix, store = uploaded
    crop = all_crops(api, prefix)[0]
    folder = f'{DERIVED}crops/{crop["image_id"]}/'
    before = store.files(folder)
    assert before, 'ingest wrote no crop of the photo'
    store.remove(folder)
    assert not store.files(folder)

    response = api.get(f'{prefix}/crops/{crop["id"]}/thumbnail')
    assert response.status_code == 200, response.text
    assert response.content[:2] == b'\xff\xd8'
    assert set(store.files(folder)) == set(before), 'the plain crop was not written again'
