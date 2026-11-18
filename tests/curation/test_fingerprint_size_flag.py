"""Which callers of the front's ``fingerprint`` ask for the size of the header: the ones that use
it do, the others (ingest, a render on a miss) do not pay for an ExifTool read per photo."""

from __future__ import annotations

from typing import Any

import pytest

from curation.reprocess_fixtures import jpeg_bytes
from src.services.curation.derived_files import DerivedPhoto, _source_file
from src.services.curation.engine_detect import oriented_size, photo_file_for_path


@pytest.mark.asyncio
async def test_the_stored_photo_for_the_engine_is_read_with_its_size(photo_front: Any) -> None:
    path = photo_front.put('a.jpg', jpeg_bytes((40, 30)))

    file = await photo_file_for_path(path, dimensions=True)

    assert file is not None
    assert oriented_size(file) == (40, 30)
    assert len(photo_front.sized) == 1


@pytest.mark.asyncio
async def test_the_stored_photo_is_read_without_its_size_by_default(photo_front: Any) -> None:
    path = photo_front.put('a.jpg', jpeg_bytes((40, 30)))

    file = await photo_file_for_path(path)

    assert file is not None
    assert file.content.size > 0
    assert photo_front.sized == []


@pytest.mark.asyncio
async def test_a_render_on_a_miss_does_not_read_the_header(photo_front: Any) -> None:
    path = photo_front.put('a.jpg', jpeg_bytes((40, 30)))

    file = await _source_file(DerivedPhoto('ab' * 16, path))

    assert file.content.size > 0
    assert photo_front.calls == [('fingerprint', [file.key])]
    assert photo_front.sized == []


@pytest.mark.asyncio
async def test_an_ingest_of_paths_does_not_read_the_header(photo_front: Any) -> None:
    from src.routers.curation.ingest import _fingerprints

    paths = [photo_front.put(f'{i}.jpg', jpeg_bytes((40, 30), seed=i)) for i in range(3)]

    got = await _fingerprints(paths)

    assert len(got) == 3
    assert len(photo_front.calls) == 1
    assert photo_front.sized == []
