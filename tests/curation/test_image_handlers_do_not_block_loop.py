"""The picture handlers look a file up in the store off the event loop."""

from __future__ import annotations

import asyncio
import contextlib
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from curation.derived_fakes import BOX, IMAGE_ID, put_derived
from src.domain import derived_keys
from src.routers.curation import images as images_router
from src.services.curation import derived_files


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

# Loop-lag budget while a lookup in the store blocks for SLOW_S: done on the loop it stalls it for
# the whole time, in a thread for a few ms.
SESSION: Any = None
MAX_LAG_S = 0.1
SLOW_S = 0.3


class _SlowStore:
    """The real store, whose lookups block like a slow disk."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def exists(self, key: str) -> bool:
        time.sleep(SLOW_S)
        return bool(self._real.exists(key))

    def local_path(self, key: str) -> Path:
        path: Path = self._real.local_path(key)
        return path


@pytest.fixture
def handlers(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, derived_store: Path, derived_engine: Any
) -> None:
    image_path = photo_front.put('big.jpg', b'\xff\xd8photo')
    for kind, name in (
        ('crops', derived_keys.crop_name(BOX)),
        ('thumbs', 'grid_360.jpg'),
        ('crops', derived_keys.crop_name((0, 0, 1, 1), 0, 0, 2000)),
    ):
        put_derived(derived_store, kind, name)

    photo = SimpleNamespace(image_id=IMAGE_ID, image_path=image_path, width=400, height=300)

    async def find_crop(*_a: Any) -> Any:
        return SimpleNamespace(photo=photo, item_key=1, bbox=tuple(BOX))

    async def find_photo(*_a: Any) -> Any:
        return photo

    async def find_region_box(*_a: Any) -> Any:
        return tuple(BOX)

    async def plates_shown(*_a: Any) -> bool:
        return False

    @contextlib.asynccontextmanager
    async def transaction(*_a: Any) -> Any:
        yield

    monkeypatch.setattr(images_router, 'project_tx', transaction)
    monkeypatch.setattr(images_router, 'plate_crops_covered', plates_shown)
    monkeypatch.setattr(images_router, 'find_crop', find_crop)
    monkeypatch.setattr(images_router, 'find_photo', find_photo)
    monkeypatch.setattr(images_router, 'find_region_box', find_region_box)
    monkeypatch.setattr(images_router, 'current_project_id', lambda: None)
    monkeypatch.setattr(
        images_router,
        'derived_photo',
        lambda s: derived_files.DerivedPhoto(s.image_id, s.image_path),
    )
    real = derived_files.build_rooted_store
    monkeypatch.setattr(derived_files, 'build_rooted_store', lambda roots: _SlowStore(real(roots)))


async def _max_lag(work: Callable[[], Awaitable[Any]]) -> float:
    loop = asyncio.get_running_loop()
    worst = 0.0
    stop = asyncio.Event()

    async def ticker() -> None:
        nonlocal worst
        while not stop.is_set():
            before = loop.time()
            await asyncio.sleep(0.005)
            worst = max(worst, loop.time() - before - 0.005)

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0.02)
    await work()
    stop.set()
    await task
    return worst


@pytest.mark.asyncio
async def test_crop_thumbnail_does_not_block_the_loop(handlers: None) -> None:
    lag = await _max_lag(lambda: images_router.crop_thumbnail('c1', SESSION, size=128))

    assert lag < MAX_LAG_S


@pytest.mark.asyncio
async def test_region_thumbnail_does_not_block_the_loop(handlers: None) -> None:
    request: Any = SimpleNamespace(headers={})
    lag = await _max_lag(
        lambda: images_router.crop_region_thumbnail('c1', request, SESSION, box_id='b1', size=128)
    )

    assert lag < MAX_LAG_S


@pytest.mark.asyncio
async def test_whole_frame_file_does_not_block_the_loop(handlers: None) -> None:
    lag = await _max_lag(lambda: images_router.image_file(IMAGE_ID, SESSION, max_dim=2000))

    assert lag < MAX_LAG_S


@pytest.mark.asyncio
async def test_image_thumbnail_does_not_block_the_loop(handlers: None) -> None:
    lag = await _max_lag(lambda: images_router.image_thumbnail(IMAGE_ID, SESSION, size=128))

    assert lag < MAX_LAG_S
