"""A camera RAW's kept preview with the store on a bucket.

Python holds no path for it: the front writes the JPEG under ``store/projects/<key>/derived/raw_previews/``
and Python reads it through the store (``open_read``) for the engine, and a route that serves the picture
names it to the front by key (``x-op-store-key``), the same answer as for any derived file.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.fake_bucket import rooted_bucket_store

from src.clients import photo_path, photo_path_answers
from src.core.store_response import store_response
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.storage_keys import raw_preview_key
from src.services.curation import raw_preview
from src.services.curation.derived_files import derived_stored_file


if TYPE_CHECKING:
    from pathlib import Path

    from fixtures.fake_bucket import FakeBucketClient

PROJECT_KEY = 7
SHA = 'ab' * 32
CONTENT = ContentRef(size=900, imohash='cd' * 16, sha256=SHA)
RAW = PhotoFile('source/photos/IMG_0001.CR2', CONTENT)
PREVIEW = raw_preview_key(PROJECT_KEY, SHA)
# header only: SOI, SOF0 claiming 4,416 x 2,944, EOI (what the 3,000 px rule reads)
JPEG = b'\xff\xd8\xff\xc0\x00\x0b\x08\x0b\x80\x11\x40\x01\x01\x11\x00\xff\xd9'
FULL_SIZE = (7752, 5178)


class Front:
    """The front's ``raw_preview`` call: names the kept key and records what it was asked."""

    def __init__(self, client: FakeBucketClient) -> None:
        self.client = client
        self.asked: list[tuple[int, list[str]]] = []

    async def raw_preview(
        self, project: int, keys: list[str]
    ) -> list[photo_path_answers.RawPreview]:
        self.asked.append((project, list(keys)))
        self.client.put(PREVIEW.removeprefix('store/'), JPEG)  # the front writes it into the bucket
        return [
            photo_path_answers.RawPreview(
                key=PREVIEW, size=len(JPEG), created=True, full_size=FULL_SIZE
            )
        ]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FakeBucketClient, Front]:
    store, client = rooted_bucket_store(monkeypatch, tmp_path / 'scratch')
    front = Front(client)
    monkeypatch.setattr(raw_preview, 'build_rooted_store', lambda _paths: store)
    monkeypatch.setattr(raw_preview, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(raw_preview, 'current_project_key', lambda: PROJECT_KEY)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
    return client, front


def decode() -> Any:
    return asyncio.run(raw_preview.decode_input(RAW))


def test_a_preview_the_front_keeps_in_the_bucket_is_read_through_the_store_and_serves(
    world: tuple[FakeBucketClient, Front],
) -> None:
    _, front = world
    got = decode()
    assert (got.photo, got.reason, got.preview_size, got.full_size) == (
        JPEG,
        'served',
        (4416, 2944),
        FULL_SIZE,
    )
    assert front.asked == [(PROJECT_KEY, [RAW.key])]


def test_the_front_is_asked_again_for_a_preview_already_kept_because_the_rule_needs_the_full_size(
    world: tuple[FakeBucketClient, Front],
) -> None:
    client, front = world
    client.put(PREVIEW.removeprefix('store/'), JPEG)
    assert decode().photo == JPEG
    assert front.asked == [(PROJECT_KEY, [RAW.key])]


def test_a_route_names_the_preview_to_the_front_by_its_store_key() -> None:
    answer = store_response(
        derived_stored_file(PREVIEW, {'Cache-Control': 'private, max-age=3600'})
    )
    assert (answer.status_code, answer.body) == (200, b'')
    assert answer.headers['x-op-store-key'] == PREVIEW.removeprefix('store/')
    assert answer.headers['content-type'] == 'image/jpeg'
