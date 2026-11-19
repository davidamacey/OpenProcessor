"""Live: the engine writes the derived files, and Python only names and sends them.

Photos are uploaded to a project of their own. The engine writes each photo's grid thumbnail and the
plain crop of each detected object at ingest, so listing the crops, which only computes names,
writes nothing. A crop thumbnail at a size is made once by the engine on the first fetch and then
served from the store. The harness's stub engine keeps no count of its calls, so the store is the
witness: a render on a miss always writes a file, so a pass that adds no file and touches none made
no engine call. A crop whose file was removed is rendered again on the next fetch, and a project
delete leaves nothing under the project's folder of the store.

``VERIFY_DERIVED_PHOTOS`` sets how many photos are uploaded (default 24; the gate runs 2,000).
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Any

import pytest

from . import _compose
from ._ingest_support import ingest_project, picture
from .conftest import VERIFY_DATA_DIR, wait_until


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


pytestmark = pytest.mark.live

STORE = VERIFY_DATA_DIR / 'store'
STORE_IN_ENGINE = '/verify-data/store'
PHOTOS = int(os.environ.get('VERIFY_DERIVED_PHOTOS', '24'))
BATCH = 50
PAGE = 200
SIZE = 32
PHOTO_SIZE = (640, 480)
VARIANT = re.compile(r'^[0-9a-f]{16}_[0-9a-f]{8}\.jpg$')


def _colour(i: int) -> tuple[int, int, int]:
    # Steps of 8: one level of difference encodes to the same JPEG at quality 90.
    return (30 + 8 * (i % 25), 30 + 8 * (i // 25 % 25), 30 + 8 * (i // 625))


# Content dedup refuses a repeated picture, so every photo of the run needs its own bytes.
assert max(_colour(PHOTOS - 1)) <= 255, 'PHOTOS exceeds the colour range'
assert len({picture(_colour(i), size=PHOTO_SIZE) for i in range(PHOTOS)}) == PHOTOS, (
    'PHOTOS exceeds the distinct encoded pictures'
)


def _project_keys() -> set[str]:
    folder = STORE / 'projects'
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def _files(folder: Path) -> dict[str, int]:
    """Every file under ``folder`` with its modification time (nanoseconds)."""
    if not folder.is_dir():
        return {}
    return {
        str(p.relative_to(folder)): p.stat().st_mtime_ns for p in folder.rglob('*') if p.is_file()
    }


def _upload(api: Any, prefix: str, count: int) -> None:
    for start in range(0, count, BATCH):
        files = [
            ('images', (f'p{i}.jpg', picture(_colour(i), size=PHOTO_SIZE), 'image/jpeg'))
            for i in range(start, min(start + BATCH, count))
        ]
        response = api.post(f'{prefix}/ingest/upload', files=files)
        assert response.status_code == 200, response.text
        assert response.json()['summary']['successful'] == len(files), response.text


def _crops(api: Any, opensearch: Any, items_index: str, prefix: str) -> list[dict[str, Any]]:
    """Every crop of the project, following the cursor."""
    opensearch.post(f'/{items_index}/_refresh').raise_for_status()
    crops: list[dict[str, Any]] = []
    cursor = None
    while True:
        params = {'limit': PAGE, **({'cursor': cursor} if cursor else {})}
        page = api.get(f'{prefix}/crops', params=params)
        assert page.status_code == 200, page.text
        body = page.json()
        crops.extend(body['crops'])
        cursor = body['next_cursor']
        if cursor is None:
            return crops


def _fetch_thumbnails(api: Any, prefix: str, crops: list[dict[str, Any]]) -> None:
    for crop in crops:
        response = api.get(f'{prefix}/crops/{crop["id"]}/thumbnail', params={'size': SIZE})
        assert response.status_code == 200, (crop['id'], response.text[:200])
        assert response.headers['content-type'] == 'image/jpeg'
        assert response.content[:2] == b'\xff\xd8'


@pytest.fixture
def uploaded(api: Any, opensearch: Any) -> Iterator[tuple[Any, str, Path]]:
    """A project with ``PHOTOS`` photos ingested: its API prefix and its derived folder."""
    keys_before = _project_keys()
    with ingest_project(api, opensearch, 'derived') as project:
        _upload(api, project.prefix, PHOTOS)
        new = _project_keys() - keys_before
        assert len(new) == 1, f'expected one new project folder under store/projects/, got {new}'
        folder = STORE / 'projects' / new.pop()
        yield project, project.prefix, folder / 'derived'
    assert wait_until(lambda: not _files(folder), timeout=240), 'the project delete left files'


def test_listing_crops_makes_no_engine_call_and_a_thumbnail_is_made_once(
    api: Any, opensearch: Any, uploaded: tuple[Any, str, Path]
) -> None:
    project, prefix, derived = uploaded
    written = _files(derived)
    assert sum(name.endswith('/grid_360.jpg') for name in written) == PHOTOS
    assert any(name.startswith('crops/') for name in written)

    crops = _crops(api, opensearch, project.items_index, prefix)
    assert len(crops) >= PHOTOS
    assert _files(derived) == written, 'listing the crops wrote or touched a derived file'

    _fetch_thumbnails(api, prefix, crops)
    made = _files(derived)
    new = {name: stamp for name, stamp in made.items() if name not in written}
    assert new, 'the first fetch at a size made no file'
    assert all(name.startswith('crops/') and VARIANT.match(name.rsplit('/', 1)[1]) for name in new)
    assert {n: made[n] for n in written} == written, 'a fetch rewrote a file that was there'

    _fetch_thumbnails(api, prefix, crops)
    assert _files(derived) == made, 'the second fetch at the same size asked the engine again'


def test_a_removed_crop_is_rendered_again_on_the_next_fetch(
    api: Any, opensearch: Any, uploaded: tuple[Any, str, Path]
) -> None:
    project, prefix, derived = uploaded
    crop = _crops(api, opensearch, project.items_index, prefix)[0]
    folder = derived / 'crops' / crop['image_id']
    before = _files(folder)
    assert before, 'ingest wrote no crop of the photo'
    # the engine's own user owns the files, so the engine container removes them
    _compose.compose(
        'exec', '-T', 'frame-engine', 'rm', '-rf', f'{STORE_IN_ENGINE}/{folder.relative_to(STORE)}'
    )
    assert not _files(folder)

    response = api.get(f'{prefix}/crops/{crop["id"]}/thumbnail')
    assert response.status_code == 200, response.text
    assert response.content[:2] == b'\xff\xd8'
    assert set(_files(folder)) == set(before), 'the plain crop was not written again'
