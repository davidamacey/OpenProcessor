"""``store_response``: the answer that names a stored file for the Rust front, which sends the object.

Python answers ``200``, an empty body, the route's own headers and ``x-op-store-key`` with the key in
the Rust form (no ``store/``). The contract is shared with ``engine/crates/op_api/src/forward/store_file.rs``.
"""

from __future__ import annotations

import pytest

from src.core.store_response import content_disposition, store_response
from src.domain.stored_file import StoredFile


SHA = 'ab' + '0' * 62
THUMB = 'store/projects/3/derived/thumbs/0b1c2d3e/grid_360.jpg'
ORIGINAL = f'store/projects/3/originals/ab/{SHA}'


def test_a_thumbnail_is_an_empty_200_with_the_rust_key_and_the_routes_headers() -> None:
    answer = store_response(
        StoredFile(THUMB, 'image/jpeg', {'Cache-Control': 'private, max-age=3600', 'ETag': '"t1"'})
    )
    assert answer.status_code == 200
    assert answer.body == b''
    assert answer.headers['x-op-store-key'] == 'projects/3/derived/thumbs/0b1c2d3e/grid_360.jpg'
    assert answer.headers['content-type'] == 'image/jpeg'
    assert answer.headers['cache-control'] == 'private, max-age=3600'
    assert answer.headers['etag'] == '"t1"'


def test_an_original_keeps_its_content_disposition() -> None:
    answer = store_response(
        StoredFile(
            ORIGINAL,
            'application/octet-stream',
            {'Content-Disposition': 'inline; filename="a.jpg"'},
        )
    )
    assert answer.headers['x-op-store-key'] == f'projects/3/originals/ab/{SHA}'
    assert answer.headers['content-disposition'] == 'inline; filename="a.jpg"'


def test_content_disposition_is_what_a_file_response_builds() -> None:
    assert content_disposition('a.json') == 'attachment; filename="a.json"'
    assert content_disposition('IMG 0001.jpg', 'inline') == (
        "inline; filename*=utf-8''IMG%200001.jpg"
    )


@pytest.mark.parametrize(
    'key',
    [
        'source/source_root/a.jpg',  # a source folder read in place: Python sends it
        'projects/3/originals/ab/x',  # the Rust form is never a Python key
        'store',
        'store/projects/../x',
        '',
    ],
)
def test_a_key_that_is_not_a_store_file_is_refused(key: str) -> None:
    with pytest.raises(ValueError, match=r'store|storage'):
        store_response(StoredFile(key, 'image/jpeg'))
