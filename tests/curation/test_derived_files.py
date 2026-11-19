"""Derived files for readers: store keys, render on a miss, and the one path function."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from curation.derived_fakes import BOX, IMAGE_ID, JPEG, PROJECT_KEY, FakeDerivedEngine, put_derived
from src.domain import derived_keys
from src.services.curation.derived_files import (
    CropCut,
    DerivedBusyError,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_key,
    crop_store_keys,
    derived_bytes,
    rendition_store_key,
    served_file,
    whole_frame_store_key,
)
from src.services.curation.ingest_gpu_decode import CALL_FAILED, DERIVED_FAILED, EngineFailure


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain import frame_engine_wire as wire
    from src.domain.content_ref import PhotoFile


@pytest.fixture
def photo(photo_front: Any) -> DerivedPhoto:
    return DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'photo bytes'))


@pytest.mark.asyncio
async def test_a_crop_that_is_stored_makes_no_engine_call(
    derived_store: Path, derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    put_derived(derived_store, 'crops', derived_keys.crop_name(BOX))
    key = await crop_store_key(photo, BOX)
    assert (
        key
        == f'store/projects/{PROJECT_KEY}/derived/crops/{IMAGE_ID}/{derived_keys.crop_name(BOX)}'
    )
    assert derived_engine.calls == []


@pytest.mark.asyncio
async def test_a_thumbnail_that_is_stored_makes_no_engine_call(
    derived_store: Path, derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    put_derived(derived_store, 'thumbs', 'grid_360.jpg')
    key = await rendition_store_key(photo, 160)
    assert key.endswith(f'derived/thumbs/{IMAGE_ID}/grid_360.jpg')
    assert derived_engine.calls == []


@pytest.mark.asyncio
async def test_a_crop_miss_asks_the_engine_once_with_no_branch_and_the_one_cut(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, photo_front: Any
) -> None:
    key = await crop_store_key(photo, BOX, pad=0.6, min_side=320, max_side=1024)
    [call] = derived_engine.calls
    assert json.loads(call['plan'].to_json()) == {
        'version': 1,
        'branches': [],
        'crops': 'none',
    }
    sent: PhotoFile = call['photo']
    assert sent.key == 'source/source_root/a.jpg'
    assert sent.content.size == len(b'photo bytes')
    spec: wire.DerivedSpec = call['derived']
    assert spec.project_key == PROJECT_KEY
    assert spec.image_id == IMAGE_ID
    assert not spec.crops
    assert spec.renditions == ()
    [cut] = spec.cuts
    assert (cut.box, cut.pad, cut.min_side, cut.max_side) == (BOX, 0.6, 320, 1024)
    assert key.endswith(derived_keys.crop_name(BOX, 0.6, 320, 1024))
    assert derived_bytes(key) == JPEG


@pytest.mark.parametrize(
    ('size', 'rendition'),
    [
        (32, 'grid_360'),
        (160, 'grid_360'),
        (360, 'grid_360'),
        (512, 'mid_720'),
        (2000, 'preview_1600'),
    ],
)
@pytest.mark.asyncio
async def test_a_thumbnail_size_maps_to_the_smallest_rendition_at_least_as_large(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, size: int, rendition: str
) -> None:
    key = await rendition_store_key(photo, size)
    assert key.endswith(f'/{rendition}.jpg')
    [call] = derived_engine.calls
    assert call['derived'].renditions == (rendition,)
    assert call['derived'].cuts == ()


@pytest.mark.parametrize('reason', [CALL_FAILED, DERIVED_FAILED, 'gpu_memory'])
@pytest.mark.asyncio
async def test_a_busy_engine_is_a_busy_error_with_a_retry_time(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, reason: str
) -> None:
    derived_engine.failure = EngineFailure(reason, 'busy')
    with pytest.raises(DerivedBusyError) as raised:
        await crop_store_key(photo, BOX)
    assert raised.value.retry_after > 0


@pytest.mark.asyncio
async def test_an_engine_that_cannot_read_the_photo_is_a_render_error(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    derived_engine.failure = EngineFailure('corrupt', 'cannot decode')
    with pytest.raises(DerivedRenderError):
        await rendition_store_key(photo, 100)


@pytest.mark.asyncio
async def test_an_answer_without_the_file_is_a_render_error(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    derived_engine.skip_writes = True
    with pytest.raises(DerivedRenderError):
        await crop_store_key(photo, BOX)


@pytest.mark.asyncio
async def test_a_missing_original_is_file_not_found(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, photo_front: Any
) -> None:
    gone = DerivedPhoto(IMAGE_ID, str(photo_front.root / 'gone.jpg'))
    with pytest.raises(FileNotFoundError):
        await crop_store_key(gone, BOX)
    assert derived_engine.calls == []


@pytest.mark.asyncio
async def test_crop_store_keys_asks_once_for_the_missing_cuts_and_keeps_the_order(
    derived_store: Path, derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    cuts = [
        CropCut((0.1, 0.1, 0.2, 0.2)),
        CropCut((0.3, 0.3, 0.4, 0.4)),
        CropCut((0.5, 0.5, 0.6, 0.6), pad=0.6, min_side=320, max_side=1024),
    ]
    put_derived(derived_store, 'crops', cuts[1].name)
    keys = await crop_store_keys(photo, cuts)
    [call] = derived_engine.calls
    assert [c.box for c in call['derived'].cuts] == [cuts[0].box, cuts[2].box]
    assert [k.rsplit('/', 1)[1] for k in keys] == [c.name for c in cuts]


@pytest.mark.asyncio
async def test_more_than_512_missing_cuts_go_in_calls_of_at_most_512(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    cuts = [CropCut((i / 10000, 0.1, i / 10000 + 0.01, 0.2)) for i in range(1, 1101)]
    keys = await crop_store_keys(photo, cuts)
    assert [len(c['derived'].cuts) for c in derived_engine.calls] == [512, 512, 76]
    assert len(keys) == 1100
    assert len(set(keys)) == 1100


@pytest.mark.asyncio
async def test_two_cuts_with_one_name_are_asked_once(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    keys = await crop_store_keys(photo, [CropCut(BOX), CropCut(BOX)])
    assert keys[0] == keys[1]
    [call] = derived_engine.calls
    assert len(call['derived'].cuts) == 1


def test_served_file_is_the_path_of_a_stored_key_and_refuses_other_keys(
    derived_store: Path,
) -> None:
    path = put_derived(derived_store, 'crops', derived_keys.crop_name(BOX))
    key = f'store/projects/{PROJECT_KEY}/derived/crops/{IMAGE_ID}/{path.name}'
    assert served_file(key) == path
    for outside in (
        f'store/projects/{PROJECT_KEY}/originals/ab/{"ab" * 32}',
        'source/source_root/a.jpg',
        'projects/default/uploads/x.jpg',
    ):
        with pytest.raises(ValueError, match='not a derived file key'):
            served_file(outside)
        with pytest.raises(ValueError, match='not a derived file key'):
            derived_bytes(outside)


@pytest.mark.parametrize(
    ('max_dim', 'rendition'), [(128, 'grid_360'), (720, 'mid_720'), (1600, 'preview_1600')]
)
@pytest.mark.asyncio
async def test_a_whole_frame_up_to_1600_is_the_smallest_rendition_that_fits(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, max_dim: int, rendition: str
) -> None:
    key = await whole_frame_store_key(photo, max_dim)
    assert key.endswith(f'/thumbs/{IMAGE_ID}/{rendition}.jpg')
    [call] = derived_engine.calls
    assert call['derived'].renditions == (rendition,)


@pytest.mark.asyncio
async def test_a_whole_frame_above_1600_is_a_whole_frame_crop_made_once(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    # 2560 is above the largest rendition, so it snaps up to the next whole-frame step (lane FDs).
    key = await whole_frame_store_key(photo, 2560)
    assert key.endswith(f'/crops/{IMAGE_ID}/{derived_keys.crop_name((0, 0, 1, 1), 0, 0, 4096)}')
    [call] = derived_engine.calls
    [cut] = call['derived'].cuts
    assert (cut.box, cut.pad, cut.min_side, cut.max_side) == ((0.0, 0.0, 1.0, 1.0), 0.0, 0, 4096)
    assert call['derived'].renditions == ()
    assert await whole_frame_store_key(photo, 2560) == key
    assert len(derived_engine.calls) == 1


@pytest.mark.asyncio
async def test_a_whole_frame_larger_than_the_engines_bound_is_held_to_it(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    await whole_frame_store_key(photo, 8192)
    [call] = derived_engine.calls
    assert call['derived'].cuts[0].max_side == derived_keys.MAX_CUT_MAX_SIDE


class _WorkerPool:
    """The engine pool a Celery job opens for itself: counts opens and closes."""

    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


@pytest.mark.asyncio
async def test_a_job_without_the_api_pool_renders_on_a_pool_it_opens_and_closes(
    derived_engine: FakeDerivedEngine,
    photo: DerivedPhoto,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Celery worker has no lifespan, so ``AppResources.frame_engine_pool`` is unset: the render
    opens one pool in the job's own event loop (a gRPC aio channel belongs to its loop) and
    closes it."""
    from src.app.resources import AppResources
    from src.clients import frame_engine
    from src.services.curation import derived_files

    opened: list[_WorkerPool] = []
    used: list[object] = []

    async def open_pool(*, pool_size: int, max_concurrent: int) -> _WorkerPool:
        opened.append(_WorkerPool())
        return opened[-1]

    async def call_engine(pool: object, *args: Any, **kwargs: Any) -> Any:
        used.append(pool)
        return await derived_engine(pool, *args, **kwargs)

    monkeypatch.setattr(AppResources, 'frame_engine_pool', None)
    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    monkeypatch.setattr(derived_files, 'call_engine', call_engine)

    await crop_store_key(photo, BOX)

    assert used == opened
    assert [p.closed for p in opened] == [1]


@pytest.mark.asyncio
async def test_a_render_in_the_api_uses_its_pool_and_opens_none(
    derived_engine: FakeDerivedEngine,
    photo: DerivedPhoto,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients import frame_engine

    async def open_pool(**_: Any) -> None:
        raise AssertionError('the API has its pool open')

    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    await crop_store_key(photo, BOX)
    assert len(derived_engine.calls) == 1
