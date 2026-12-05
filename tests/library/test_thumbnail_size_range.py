"""The photo thumbnail route takes every size up to the largest stored rendition, so a grid tile can ask
for the 720 or 1600 px one that is sharp at its tile size (offline)."""

from __future__ import annotations

import typing

import pytest
from pydantic import TypeAdapter, ValidationError

from src.domain import derived_keys
from src.routers.curation import images


def _size() -> TypeAdapter[int]:
    return TypeAdapter(typing.get_type_hints(images.image_thumbnail, include_extras=True)['size'])


@pytest.mark.parametrize('side', [rendition.long_side for rendition in derived_keys.RENDITIONS])
def test_the_thumbnail_route_takes_the_long_side_of_every_stored_rendition(side: int) -> None:
    assert _size().validate_python(side) == side


def test_the_thumbnail_route_refuses_a_size_above_the_largest_stored_rendition() -> None:
    with pytest.raises(ValidationError):
        _size().validate_python(derived_keys.RENDITIONS[-1].long_side + 1)
