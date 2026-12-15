"""What a job that renders many files reads once: the store for a whole page of cuts, the front for the
photos with no content, and the engine pool for the whole run (not one per render)."""

from __future__ import annotations

from typing import Any

import pytest

from curation.derived_fakes import BOX, IMAGE_ID, put_derived
from src.app.resources import AppResources, job_frame_engine_pool
from src.clients import frame_engine
from src.clients.model_pool import AsyncModelPool
from src.domain.content_ref import ContentRef
from src.services.curation import derived_files
from src.services.curation.derived_files import (
    CropCut,
    DerivedBusyError,
    DerivedPhoto,
    missing_cuts,
    photos_with_content,
)
from tests._fake_args import fake_as


OTHER_ID = 'cd' * 16
HERE = CropCut(BOX, max_side=160)
GONE = CropCut(BOX, max_side=320)


@pytest.mark.asyncio
async def test_missing_cuts_reads_the_store_once_for_every_photo_and_keeps_each_photos_order(
    derived_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    put_derived(derived_store, 'crops', HERE.name)
    reads: list[int] = []
    real = derived_files._exists_all

    def counted(keys: Any) -> list[bool]:
        reads.append(len(keys))
        return real(keys)

    monkeypatch.setattr(derived_files, '_exists_all', counted)
    first = DerivedPhoto(IMAGE_ID, 'a.jpg')
    second = DerivedPhoto(OTHER_ID, 'b.jpg')
    found = await missing_cuts([(first, [GONE, HERE]), (second, [HERE, GONE])])
    assert found == [[GONE], [HERE, GONE]]
    assert reads == [4]


@pytest.mark.asyncio
async def test_photos_with_content_asks_the_front_once_for_the_photos_that_have_none(
    photo_front: Any,
) -> None:
    held = ContentRef.of_bytes(b'held')
    photos = [
        DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'one')),
        DerivedPhoto(OTHER_ID, photo_front.put('b.jpg', b'held'), content=held),
        DerivedPhoto('ef' * 16, photo_front.put('c.jpg', b'three')),
    ]
    out = await photos_with_content(photos)
    [(call, keys)] = photo_front.calls
    assert call == 'fingerprint'
    assert len(keys) == 2
    assert [p.content for p in out if isinstance(p, DerivedPhoto)] == [
        ContentRef.of_bytes(b'one'),
        held,
        ContentRef.of_bytes(b'three'),
    ]


@pytest.mark.asyncio
async def test_a_photo_the_front_cannot_read_comes_back_as_its_error_and_the_rest_go_on(
    photo_front: Any,
) -> None:
    good = DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'one'))
    gone = DerivedPhoto(OTHER_ID, str(photo_front.root / 'missing.jpg'))
    out = await photos_with_content([gone, good])
    assert isinstance(out[0], FileNotFoundError)
    assert isinstance(out[1], DerivedPhoto)
    assert out[1].content == ContentRef.of_bytes(b'one')


@pytest.mark.asyncio
async def test_an_unavailable_front_is_a_busy_error(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.clients import photo_path_errors

    async def down(*_a: Any, **_k: Any) -> Any:
        raise photo_path_errors.PhotoPathUnavailableError('down')

    monkeypatch.setattr(photo_front, 'fingerprint', down)
    with pytest.raises(DerivedBusyError):
        await photos_with_content([DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'one'))])


@pytest.mark.asyncio
async def test_a_job_holds_one_engine_pool_for_every_render_where_a_reader_opens_one_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[object] = []

    class Pool:
        closed = False

        async def close(self) -> None:
            self.closed = True

    async def open_pool(**_k: Any) -> Pool:
        opened.append(pool := Pool())
        return pool

    monkeypatch.setattr(AppResources, 'frame_engine_pool', None)
    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    for _ in range(3):
        async with derived_files._engine_pool():
            pass
    assert len(opened) == 3

    opened.clear()
    held = Pool()
    with job_frame_engine_pool(fake_as(AsyncModelPool, held)):
        used: list[object] = []
        for _ in range(3):
            async with derived_files._engine_pool() as pool:
                used.append(pool)
    assert used == [held] * 3
    assert opened == []
    assert AppResources.frame_engine_pool is None
    assert not held.closed
