"""``missing_crop_cuts``: the cuts of one photo whose file is not in the store (the check ``crop_store_keys`` makes)."""

from __future__ import annotations

from typing import Any

import pytest

from curation.derived_fakes import BOX, IMAGE_ID, put_derived
from src.services.curation.derived_files import (
    CropCut,
    DerivedPhoto,
    crop_store_keys,
    missing_crop_cuts,
)


PHOTO = DerivedPhoto(IMAGE_ID, '/photos/a.jpg')
HERE = CropCut(BOX, max_side=1200)
GONE = CropCut(BOX, max_side=1500)


@pytest.mark.asyncio
async def test_only_the_cuts_without_a_file_are_listed_in_order(derived_store: Any) -> None:
    put_derived(derived_store, 'crops', HERE.name)
    other = CropCut(BOX, max_side=1800)
    assert await missing_crop_cuts(PHOTO, [GONE, HERE, other]) == [GONE, other]


@pytest.mark.asyncio
async def test_nothing_is_missing_when_every_file_is_there(derived_store: Any) -> None:
    put_derived(derived_store, 'crops', HERE.name)
    assert await missing_crop_cuts(PHOTO, [HERE]) == []


@pytest.mark.asyncio
async def test_crop_store_keys_has_the_engine_write_exactly_the_missing_cuts(
    derived_store: Any, derived_engine: Any, photo_front: Any
) -> None:
    put_derived(derived_store, 'crops', HERE.name)
    photo = DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'photo bytes'))
    keys = await crop_store_keys(photo, [HERE, GONE, GONE])
    [call] = derived_engine.calls
    assert [c.name for c in call['derived'].cuts] == [GONE.name]
    assert len(keys) == 3
    assert await missing_crop_cuts(PHOTO, [HERE, GONE]) == []
