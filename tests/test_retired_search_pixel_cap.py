"""The engine's own size limit answers the 413 of the search by picture: the curation config has no pixel cap."""

from __future__ import annotations

import dataclasses

from src.config.curation import CurationConfig


def test_the_curation_config_has_no_pixel_cap_field() -> None:
    assert 'search_image_max_pixels' not in {f.name for f in dataclasses.fields(CurationConfig)}
