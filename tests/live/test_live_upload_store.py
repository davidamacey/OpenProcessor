"""Live: an upload is kept in the durable store under its project's key, and only there.

Four photos (two with equal bytes) go to a new project. The harness store folder
(``VERIFY_DATA_DIR/store``, the named volume of the front) then holds one file per distinct photo
under ``projects/<project key>/originals/<xx>/<sha256>``, nothing under ``landing/`` and nothing
under the project's ``uploads`` folder. The files survive a restart of the front and the API, the
same photos uploaded again add nothing, a combine gives the target project its own files, and the
project deletes remove them. The project key is not served; the one new folder under
``store/projects/`` after a step is the key of the project that step made or filled.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from . import _compose
from ._combine_support import combine, wait_project_deleted
from ._ingest_support import ingest_project, picture
from .conftest import API_PREFIX, VERIFY_DATA_DIR, request_when_free, wait_until


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.live

STORE = VERIFY_DATA_DIR / 'store'
STATE_PROJECTS = VERIFY_DATA_DIR / 'state' / 'projects'
RED, GREEN, BLUE = (200, 30, 30), (30, 200, 30), (30, 30, 200)
PHOTOS = {'red.jpg': RED, 'green.jpg': GREEN, 'blue.jpg': BLUE, 'red-copy.jpg': RED}


def _project_keys() -> set[str]:
    folder = STORE / 'projects'
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob('*') if p.is_file()) if folder.is_dir() else []


def _upload(api: Any, prefix: str) -> dict[str, Any]:
    response = api.post(
        f'{prefix}/ingest/upload',
        files=[('images', (name, picture(rgb), 'image/jpeg')) for name, rgb in PHOTOS.items()],
    )
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _only_new_key(before: set[str]) -> str:
    new = _project_keys() - before
    assert len(new) == 1, f'expected one new project folder under store/projects/, got {new}'
    return new.pop()


def _api_answers(api: Any) -> bool:
    # /live is the front's own and answers before api-py is up; /ready reaches api-py.
    try:
        return bool(api.get('/ready', timeout=20.0).status_code == 200)
    except Exception:  # the API is still restarting
        return False


def _image_ids(api: Any, prefix: str) -> list[str]:
    page = api.get(f'{prefix}/images', params={'limit': 100})
    assert page.status_code == 200, page.text
    return [card['image_id'] for card in page.json()['items']]


def _assert_every_photo_served(api: Any, prefix: str, expected: int) -> None:
    ids = _image_ids(api, prefix)
    assert len(ids) == expected, ids
    for image_id in ids:
        served = api.get(f'{prefix}/images/{image_id}/file')
        assert served.status_code == 200, (image_id, served.text[:200])


def _assert_originals(folder: Path) -> list[Path]:
    """Three files, each named by the SHA-256 of its bytes and as long as the picture it holds."""
    files = _files(folder)
    assert len(files) == 3, files
    sizes = {len(picture(rgb)) for rgb in (RED, GREEN, BLUE)}
    for path in files:
        data = path.read_bytes()
        assert path.name == hashlib.sha256(data).hexdigest(), path
        assert path.parent.name == path.name[:2], path
        assert len(data) in sizes, path
    return files


def test_uploads_live_in_the_store_survive_a_restart_and_follow_combine_and_delete(
    api: Any,
) -> None:
    target = f'storecomb{uuid.uuid4().hex[:6]}'
    keys_before = _project_keys()
    with ingest_project(api, 'storeup') as source:
        first = _upload(api, source.prefix)
        assert first['summary']['successful'] == 3, first
        assert first['summary']['duplicates'] == 1, first
        source_key = _only_new_key(keys_before)
        source_originals = STORE / 'projects' / source_key / 'originals'
        source_files = _assert_originals(source_originals)
        assert not _files(STORE / 'landing' / source_key), 'a landed file was left behind'
        assert not _files(STATE_PROJECTS / source.slug / 'uploads'), (
            'an upload wrote under uploads/'
        )

        _compose.compose('restart', 'front', 'api', timeout=300)
        assert wait_until(lambda: _api_answers(api), timeout=240)
        _assert_every_photo_served(api, source.prefix, 3)

        again = _upload(api, source.prefix)
        assert again['summary']['duplicates'] == 4, again
        assert _files(source_originals) == source_files

        keys_before_combine = _project_keys()
        combine(api, [source.slug], target, 'Store combine live')
        target_key = _only_new_key(keys_before_combine)
        target_files = _assert_originals(STORE / 'projects' / target_key / 'originals')
        assert {p.name for p in target_files} == {p.name for p in source_files}

    # leaving the block deleted the source project: its files are gone, the copy is its own
    wait_project_deleted(api, source.slug)
    assert not _files(STORE / 'projects' / source_key)
    assert [p.name for p in _files(STORE / 'projects' / target_key / 'originals')] == [
        p.name for p in target_files
    ]
    _assert_every_photo_served(api, f'{API_PREFIX}/projects/{target}', 3)

    deleted = request_when_free(
        lambda: api.delete(f'{API_PREFIX}/projects/{target}', params={'confirm': target}),
        busy='project_busy',
        timeout=150.0,
    )
    assert deleted.status_code == 202, deleted.text
    wait_project_deleted(api, target)
    assert not _files(STORE / 'projects' / target_key)
