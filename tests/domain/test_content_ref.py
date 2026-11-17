"""``ContentRef`` and the two hash functions the byte paths and the front's answers must agree on."""

from __future__ import annotations

import hashlib
import io

import imohash
import pytest

from src.domain.content_ref import ContentRef, PhotoFile, imohash_hex, sha256_hex
from src.services.near_duplicates.content_key import content_imohash, content_sha256


@pytest.mark.parametrize('size', [0, 1, 1000, 131_072, 400_000])
def test_of_bytes_equals_the_content_key_hashes(size: int) -> None:
    data = bytes(i % 251 for i in range(size))
    ref = ContentRef.of_bytes(data)
    assert ref == ContentRef(size=size, imohash=content_imohash(data), sha256=content_sha256(data))
    assert len(ref.imohash) == 32
    assert len(ref.sha256) == 64


def test_the_two_functions_are_the_library_calls() -> None:
    data = b'abc' * 50_000
    assert imohash_hex(data) == imohash.hashfileobject(io.BytesIO(data)).hex()
    assert sha256_hex(data) == hashlib.sha256(data).hexdigest()


def test_a_photo_file_is_a_key_and_its_content() -> None:
    ref = ContentRef.of_bytes(b'x')
    photo = PhotoFile(key='source/source_root/a.jpg', content=ref)
    assert photo.content is ref
    with pytest.raises(AttributeError):
        photo.key = 'other'  # type: ignore[misc]
