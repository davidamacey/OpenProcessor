"""``NewPhoto.source_version`` reaches the insert values, with no database."""

from __future__ import annotations

import uuid
from typing import Any

from src.db.repos import photos
from src.db.repos.photos import NewPhoto


PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')


def _new(**more: Any) -> NewPhoto:
    return NewPhoto(
        image_id='a' * 32,
        imohash=b'\x01' * 16,
        content_sha256=b'\x02' * 32,
        storage_key='source/a/b.jpg',
        size_bytes=3,
        width=2,
        height=2,
        frame=1,
        decode_route='jpeg',
        source='folder',
        **more,
    )


def test_a_new_photo_carries_its_source_version_and_defaults_to_unknown() -> None:
    assert photos._values(PROJECT, _new())['source_version'] is None
    assert photos._values(PROJECT, _new(source_version='5:3'))['source_version'] == '5:3'
