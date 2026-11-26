"""A slideshow render with the store on a bucket (real FFmpeg, the database and the engine faked).

The photos and the crop files the render reads are in the bucket: Python asks no path for them, the engine
call takes the photo's key, and the crop files FFmpeg reads are fetched into one scratch folder the render
removes. The render's own file and the music tracks are under the local ``projects`` root (not the
bucket), so they are written and read as on folders.
"""

from __future__ import annotations

import asyncio
import dataclasses
import shutil
from typing import TYPE_CHECKING, Any

import pytest
import test_render_job as base
from fixtures.fake_bucket import files_under, rooted_bucket_store

from src.services.library.render import crops, render_job


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fixtures.fake_bucket import FakeBucketClient

    from src.clients.storage.roots import RootedStore
    from src.services.curation.derived_files import CropCut, DerivedPhoto

pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='no ffmpeg on this host')

world = base.world  # the faked database and engine of the folder-store render tests
ORIGINAL = 'store/projects/7/originals/ab/' + 'cd' * 32


class MixedStore(base.FakeStore):
    """The ``projects`` root as a folder (the render's file) and the ``store`` root as a bucket: a bucket
    key has no path, and the call that would ask for one is recorded."""

    def __init__(self, root: Path, bucket: RootedStore) -> None:
        super().__init__(root)
        self.bucket = bucket
        self.asked: list[str] = []

    def local_path_for(self, key: str, *, write: bool = False) -> Path:
        self.asked.append(key)
        return super().local_path_for(key, write=write)

    def remote(self, root: str) -> bool:
        return root == 'store'

    def fetch(self, key: str, dest_file: Path) -> None:
        self.bucket.fetch(key, dest_file)


class Engine:
    """Stands for ``crop_store_keys``: writes one bucket object per cut, as the real engine does on a miss,
    and records the photos it was asked about."""

    def __init__(self, client: FakeBucketClient, pictures: dict[str, bytes]) -> None:
        self.client = client
        self.pictures = pictures
        self.photos: list[DerivedPhoto] = []

    async def __call__(self, photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        self.photos.append(photo)
        keys = [f'store/projects/7/derived/crops/ab/{photo.image_id}/{c.name}' for c in cuts]
        for key in keys:
            self.client.put(key.removeprefix('store/'), self.pictures[photo.image_id])
        return keys


@dataclasses.dataclass
class Bucketed:
    world: base.World
    store: MixedStore
    client: FakeBucketClient
    engine: Engine
    scratch: Path


@pytest.fixture
def bucketed(world: base.World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Bucketed:
    scratch = tmp_path / 'scratch'
    bucket, client = rooted_bucket_store(monkeypatch, scratch)
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    mixed = MixedStore(tmp_path / 'projects', bucket)
    pictures = {
        image_id: (world.pictures / f'{"abc"[i]}.png').read_bytes()
        for i, image_id in enumerate(base.IDS)
    }
    engine = Engine(client, pictures)
    original_load = render_job.load_photos

    async def load(session: Any, project: Any, keys: Any) -> list[Any]:
        rows = await original_load(session, project, keys)
        return [dataclasses.replace(row, storage_key=ORIGINAL) for row in rows]

    monkeypatch.setattr(crops, 'crop_store_keys', engine)
    monkeypatch.setattr(render_job, 'shot_files', crops.shot_files)
    monkeypatch.setattr(render_job, 'build_rooted_store', lambda _paths: mixed)
    monkeypatch.setattr(render_job, 'load_photos', load)
    world.store = mixed
    return Bucketed(world, mixed, client, engine, scratch)


def test_a_render_asks_no_path_for_the_bucket_fetches_the_crops_and_keeps_its_file_local(
    bucketed: Bucketed,
) -> None:
    world = bucketed.world
    result = asyncio.run(render_job.run(base._ctx(world)))  # the shared test context
    assert result['shots'] == 3
    assert not world.failed
    assert [k for k in bucketed.store.asked if k.startswith('store/')] == []
    assert {p.storage_key for p in bucketed.engine.photos} == {ORIGINAL}
    assert {p.image_path for p in bucketed.engine.photos} == {ORIGINAL}
    assert len(bucketed.client.downloads) == 3  # one crop file per shot, each fetched once
    arguments = ' '.join(world.runs[0])
    assert str(bucketed.scratch) in arguments  # FFmpeg read the fetched copies
    final = bucketed.store.root / render_job.output_keys(base.SLUG, base.RENDER_ID)[1]
    assert final.is_file()
    assert world.done is not None
    assert files_under(bucketed.scratch) == []


def test_a_bucket_that_cannot_give_a_crop_fails_the_render_as_store_unavailable(
    bucketed: Bucketed,
) -> None:
    from botocore.exceptions import ClientError

    from src.domain.job_failure import JobFailedError

    bucketed.client.fail_download = ClientError(
        {'Error': {'Code': '503'}, 'ResponseMetadata': {'HTTPStatusCode': 503}}, 'GetObject'
    )
    with pytest.raises(JobFailedError) as caught:
        asyncio.run(render_job.run(base._ctx(bucketed.world)))  # the shared test context
    assert caught.value.code == 'store_unavailable'
    assert bucketed.world.failed
    assert files_under(bucketed.scratch) == []


def test_the_fetched_crops_are_removed_when_the_render_fails(bucketed: Bucketed) -> None:
    from src.domain.job_failure import JobFailedError
    from src.services.library.video import ffmpeg

    world = bucketed.world
    world.run_results = [ffmpeg.RunResult(1, 'Invalid data found', False, False)]
    with pytest.raises(JobFailedError):
        asyncio.run(render_job.run(base._ctx(world)))  # the shared test context
    assert world.failed
    assert files_under(bucketed.scratch) == []
