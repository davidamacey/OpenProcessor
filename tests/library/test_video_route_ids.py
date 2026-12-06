"""The id forms the video routes read: a video is addressed by its ``image_id``, the 32 hex digits every
tile carries, and a track by its dashed id."""

from __future__ import annotations

import uuid

import pytest
from fastapi import HTTPException

from src.domain.wire_ids import to_wire
from src.routers.curation import _library_ids


IMAGE = uuid.uuid4()


def test_a_video_is_read_by_its_hex_image_id_and_a_track_by_its_dashed_id() -> None:
    assert _library_ids.wire_uuid('video', to_wire(IMAGE)) == IMAGE
    assert _library_ids.wire_uuid('track', str(IMAGE)) == IMAGE
    for kind, bad in (('video', str(IMAGE)), ('track', to_wire(IMAGE)), ('video', 'nope')):
        with pytest.raises(HTTPException) as refused:
            _library_ids.wire_uuid(kind, bad)
        assert refused.value.status_code == 404
