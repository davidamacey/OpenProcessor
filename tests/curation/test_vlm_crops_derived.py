"""The crops sent to a VLM are derived files: one engine call per photo, the file's bytes on the wire."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from curation.derived_fakes import IMAGE_ID, JPEG, FakeDerivedEngine
from src.services.curation import vlm_batch
from src.services.curation.derived_files import DerivedBusyError, DerivedPhoto
from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure
from src.services.curation.vlm_batch import CropRequest, crop_jpegs, vlm_crop_jpegs
from src.services.curation.vlm_class_batch import VlmContext, chunk_crops
from tests._fake_args import fake_as


BOX_A = (0.1, 0.2, 0.5, 0.6)
BOX_B = (0.5, 0.5, 0.9, 0.9)


@pytest.fixture
def photo(photo_front: Any) -> DerivedPhoto:
    return DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'photo bytes'))


@pytest.mark.asyncio
async def test_the_picture_sent_is_the_derived_files_bytes_cut_at_the_vlm_size(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    found = await vlm_crop_jpegs([CropRequest('item-1', photo, BOX_A)])

    assert found == {'item-1': JPEG}
    [call] = derived_engine.calls
    [cut] = call['derived'].cuts
    assert (cut.box, cut.pad, cut.min_side, cut.max_side) == (BOX_A, 0.0, 256, 1024)
    assert call['photo'].key == 'source/source_root/a.jpg'


@pytest.mark.parametrize(('cap', 'sides'), [(0, (256, 1024)), (768, (256, 768)), (128, (128, 128))])
@pytest.mark.asyncio
async def test_a_small_crop_is_enlarged_by_the_engine_but_never_past_the_set_cap(
    derived_engine: FakeDerivedEngine,
    photo: DerivedPhoto,
    monkeypatch: pytest.MonkeyPatch,
    cap: int,
    sides: tuple[int, int],
) -> None:
    monkeypatch.setattr(
        vlm_batch, 'get_curation_config', lambda: SimpleNamespace(vlm_crop_max_side=cap)
    )

    await vlm_crop_jpegs([CropRequest('item-1', photo, BOX_A)])

    [cut] = derived_engine.calls[0]['derived'].cuts
    assert (cut.min_side, cut.max_side) == sides


@pytest.mark.asyncio
async def test_the_crops_of_one_photo_are_one_engine_call(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    found = await vlm_crop_jpegs(
        [CropRequest('item-1', photo, BOX_A), CropRequest('item-2', photo, BOX_B)]
    )

    assert set(found) == {'item-1', 'item-2'}
    [call] = derived_engine.calls
    assert [c.box for c in call['derived'].cuts] == [BOX_A, BOX_B]


@pytest.mark.asyncio
async def test_a_source_size_crop_asks_for_no_size_bound(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    await crop_jpegs([CropRequest('item-1', photo, BOX_A)], max_side=0)

    [cut] = derived_engine.calls[0]['derived'].cuts
    assert (cut.min_side, cut.max_side) == (0, 0)


@pytest.mark.asyncio
async def test_a_photo_whose_file_is_gone_leaves_its_crops_out_and_the_others_stay(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, photo_front: Any
) -> None:
    gone = DerivedPhoto('cd' * 16, str(photo_front.root / 'gone.jpg'))

    found = await vlm_crop_jpegs(
        [CropRequest('ok', photo, BOX_A), CropRequest('gone', gone, BOX_A)]
    )

    assert found == {'ok': JPEG}


@pytest.mark.asyncio
async def test_a_busy_engine_is_raised_not_turned_into_missing_crops(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto
) -> None:
    derived_engine.failure = EngineFailure(CALL_FAILED, 'busy')

    with pytest.raises(DerivedBusyError):
        await vlm_crop_jpegs([CropRequest('item-1', photo, BOX_A)])


@pytest.mark.asyncio
async def test_chunk_crops_sends_the_derived_file_and_drops_an_item_whose_root_is_unreachable(
    derived_engine: FakeDerivedEngine, photo: DerivedPhoto, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.db.repos.photo_reads import CropSource, PhotoSource
    from src.services.curation import vlm_class_batch
    from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK

    def source(image_id: str, box: tuple[float, float, float, float], key: int) -> CropSource:
        return CropSource(
            PhotoSource(key, image_id, 'a/b.jpg', 1, '00', None, 10, 10), key, box, 'car', 0.9
        )

    def reachable(p: PhotoSource) -> DerivedPhoto:
        if p.image_id != photo.image_id:
            raise RequestRejectedError(status_code=404, detail='not reachable')
        return photo

    monkeypatch.setattr(vlm_class_batch, 'derived_photo', reachable)
    ctx = SimpleNamespace(labeler=SimpleNamespace(_pack=GENERIC_ITEM_PACK, crop_max_side=None))
    crops_by_id = {'a': source(photo.image_id, BOX_A, 1), 'b': source('ff' * 16, BOX_B, 2)}

    crops = await chunk_crops(crops_by_id, fake_as(VlmContext, ctx))

    assert [(c.img_id, c.jpeg_bytes) for c in crops] == [('a', JPEG)]
