"""A crop's key is the engine's layout: the project key, the photo's wire id and the crop name."""

from __future__ import annotations

import pytest

from src.domain import derived_keys
from src.domain.storage_keys import ParsedKey, crop_key, parse_key


IMAGE = '0123456789abcdef0123456789abcdef'
BOX = (0.1, 0.2, 0.5, 0.6)
UNSAFE = 'unsafe storage|unknown storage root|image id|project key'


def test_capped_and_uncapped_crops_get_different_keys() -> None:
    plain = derived_keys.crop_name(BOX)
    capped = derived_keys.crop_name(BOX, 0.6, 320, 1024)
    assert crop_key(12, IMAGE, plain) != crop_key(12, IMAGE, capped)


def test_key_shape_and_round_trip() -> None:
    name = derived_keys.crop_name(BOX)
    key = crop_key(12, IMAGE, name)
    assert key == f'store/projects/12/derived/crops/{IMAGE}/{name}'
    assert name.endswith('_0.jpg')
    assert parse_key(key) == ParsedKey('store', ('projects', '12', 'derived', 'crops', IMAGE, name))


@pytest.mark.parametrize('image_id', ['42', IMAGE.upper(), '../' + IMAGE[3:], ''])
def test_unsafe_ids_are_refused(image_id: str) -> None:
    with pytest.raises(ValueError, match=UNSAFE):
        crop_key(12, image_id, derived_keys.crop_name(BOX))


@pytest.mark.parametrize('project_key', [0, -1, 1.5, True])
def test_the_project_key_is_a_positive_int(project_key: object) -> None:
    with pytest.raises(ValueError, match=UNSAFE):
        crop_key(project_key, IMAGE, derived_keys.crop_name(BOX))  # type: ignore[arg-type]


@pytest.mark.parametrize('name', ['../x.jpg', 'a_0.jpg', 'grid_360.jpg', ''])
def test_the_name_must_be_a_crop_name(name: str) -> None:
    with pytest.raises(ValueError, match=UNSAFE):
        crop_key(12, IMAGE, name)


@pytest.mark.parametrize('max_side', [-1, 1.5, True, 8193])
def test_max_side_must_be_a_non_negative_int(max_side: object) -> None:
    with pytest.raises(ValueError, match='max_side'):
        derived_keys.crop_name(BOX, 0.6, 320, max_side)  # type: ignore[arg-type]
