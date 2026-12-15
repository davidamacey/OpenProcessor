"""Erasing prepared videos and RAW previews with the store on a bucket.

Python removes a prepared version with ``delete_prefix`` of its folder (a superseded or failed attempt, the
cache's eviction, the sweep of folders whose video row is gone); the bucket store deletes by batches of
1,000 objects. A RAW preview is removed by the front's ``forget_derived`` with the path the erase list
names, which must be the path the preview is written to. The front's own delete of a whole project is
proven by the live test (``tests/live/test_live_bucket_media.py``).
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.fake_bucket import rooted_bucket_store

from src.domain import video_keys
from src.domain.derived_keys import raw_preview_path
from src.domain.storage_keys import raw_preview_key
from src.services.erasure.files import RAW_PREVIEW, split_entries
from src.services.library.video import cache
from tests._fake_args import fake_sessionmaker


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fixtures.fake_bucket import FakeBucketClient

    from src.clients.storage.roots import RootedStore

PROJECT_KEY = 7
SHA = 'ab' * 32
KEPT = uuid.UUID(int=1)
ERASED = uuid.UUID(int=2)


def s3(key: str) -> str:
    return key.removeprefix('store/')


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[RootedStore, FakeBucketClient]:
    store, client = rooted_bucket_store(monkeypatch, tmp_path / 'scratch')
    for video in (KEPT, ERASED):
        for mode, name in (('remux', 'remux.mp4'), ('transcode', 'seg_00000.m4s')):
            for attempt in (3, 30):
                folder = video_keys.playable_folder(PROJECT_KEY, video, mode, attempt)
                client.put(s3(video_keys.hls_file(folder, 'init.mp4')), b'x')
                client.put(s3(f'{folder}/{name}'), b'x')
    client.put(s3(raw_preview_key(PROJECT_KEY, SHA)), b'jpeg')
    return store, client


def test_a_prepared_folder_is_removed_whole_and_a_neighbour_attempt_stays(
    bucket: tuple[RootedStore, FakeBucketClient],
) -> None:
    store, client = bucket
    folder = video_keys.playable_folder(PROJECT_KEY, ERASED, 'transcode', 3)
    assert store.delete_prefix(folder) == 2
    left = set(client.objects)
    assert not [k for k in left if '/transcode-3/' in k and str(ERASED.hex) in k]
    assert any('/transcode-30/' in k for k in left)  # whole path segments: 3 is not 30
    assert any(KEPT.hex in k for k in left)


def test_the_sweep_of_videos_without_a_row_empties_their_folders_on_a_bucket(
    bucket: tuple[RootedStore, FakeBucketClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, client = bucket

    @asynccontextmanager
    async def tx(*_a: Any) -> AsyncIterator[None]:
        yield None

    async def project_keys(_session: Any) -> list[int]:
        return [PROJECT_KEY]

    async def without_row(_session: Any, _project: int, ids: list[uuid.UUID]) -> list[uuid.UUID]:
        return [i for i in ids if i == ERASED]

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(cache, 'deployment_tx', tx)
    monkeypatch.setattr(cache.repo, 'project_keys', project_keys)
    monkeypatch.setattr(cache.repo, 'videos_without_row', without_row)
    cleared = asyncio.run(cache.reap_orphans(fake_sessionmaker(lambda: session()), store=store))
    assert cleared == 1
    assert not [k for k in client.objects if ERASED.hex in k]
    assert [k for k in client.objects if KEPT.hex in k]
    assert s3(raw_preview_key(PROJECT_KEY, SHA)) in client.objects  # not a video folder


def test_a_raw_previews_erase_entry_names_the_path_the_preview_is_written_to() -> None:
    pending = split_entries([f'{RAW_PREVIEW}:{SHA}'], PROJECT_KEY)
    [path] = pending.raw_previews.values()
    assert path == raw_preview_path(SHA)
    assert raw_preview_key(PROJECT_KEY, SHA) == f'store/projects/{PROJECT_KEY}/derived/{path}'
