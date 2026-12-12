"""A Live clip's stream facts are read through the front's small ExifTool pool: a burst waits for a slot.

The front's ``tracks`` pool admits ``pool size + 4 x pool size`` calls and answers any more with ``failed``/``busy``
at once, so 13 clips finishing together saw the sixth and later refused with 503 after their whole transfer
(install of 12 Dec). ``pre-finish`` now waits for a slot a bounded time (tenacity ``stop_after_delay``, the
pattern the photo-path client already uses for its own retries) and only past the bound answers 503 with
``Retry-After``. The fakes are ``tests/phone/_upload_world.py``; the pool here is the front's rule in miniature.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

import pytest

from phone._upload_world import (
    CLIP_TRACKS,
    DEVICE_ID,
    LOCAL_REF,
    ORIGINAL,
    SHA,
    World,
    create,
    hook,
    install_world,
    refusal_of,
)
from src.clients.photo_path_errors import PhotoPathError
from src.services.phone import upload_finish
from src.services.phone.upload_refusal import RETRY_AFTER_S


if TYPE_CHECKING:
    from collections.abc import Callable

POOL_SIZE = 1
ADMITTED = (
    POOL_SIZE + POOL_SIZE * 4
)  # the front's admission semaphore: the 6th concurrent call is refused
READ_S = 0.02
BUSY = PhotoPathError(key='k', kind='failed', detail='busy')
STORED = {
    'OP-Library': 'photos',
    'OP-Device': DEVICE_ID,
    'OP-Role': 'motion',
    'OP-Of': ORIGINAL,
    'OP-Sha256': SHA,
    'OP-Local-Ref': LOCAL_REF,
}


def finish() -> Any:
    return hook(
        'pre-finish',
        header={},
        metadata=STORED,
        upload_id='12-0f3a9c1e',
        path='/data/store/phone-uploads/12-0f3a9c1e',
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = install_world(monkeypatch)
    monkeypatch.setattr(upload_finish, 'TRACKS_RETRY_BASE_S', 0.01)
    monkeypatch.setattr(upload_finish, 'TRACKS_RETRY_MAX_S', 0.05)
    return w


def _pool(monkeypatch: pytest.MonkeyPatch, answer: Callable[[], Any]) -> list[int]:
    """Replace ``tracks`` by the front's rule: one reader at a time, ``ADMITTED`` calls at once, the rest ``busy``."""
    inside = [0]
    peak = [0]
    reader = asyncio.Semaphore(POOL_SIZE)
    real = upload_finish.photo_path.get_photo_path_client()

    class Client:
        async def keep(self, project_key: int, keys: list[str]) -> list[Any]:
            return await real.keep(project_key, keys)

        async def adopt_upload(self, *args: Any) -> Any:
            return await real.adopt_upload(*args)

        async def tracks(self, key: str, size: int) -> Any:
            if inside[0] >= ADMITTED:
                return BUSY
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
            try:
                async with reader:
                    await asyncio.sleep(READ_S)
                    return answer()
            finally:
                inside[0] -= 1

    monkeypatch.setattr(upload_finish.photo_path, 'get_photo_path_client', lambda: Client())
    return peak


@pytest.mark.asyncio
async def test_a_burst_larger_than_the_pools_admission_all_finish_within_the_bound(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    peak = _pool(monkeypatch, lambda: CLIP_TRACKS)
    monkeypatch.setattr(upload_finish, 'TRACKS_WAIT_S', 5.0)
    started = time.monotonic()

    answers = await asyncio.gather(*(create(finish()) for _ in range(ADMITTED + 8)))

    assert time.monotonic() - started < 5.0
    assert peak[0] == ADMITTED, 'the burst did reach the pool admission, so the retry was needed'
    assert [a['HTTPResponse']['Header']['OP-Result'] for a in answers] == ['member'] * len(answers)
    assert len(world.clips) == len(answers)


@pytest.mark.asyncio
async def test_a_pool_that_stays_busy_past_the_bound_is_a_503_with_retry_after(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pool(monkeypatch, lambda: BUSY)
    monkeypatch.setattr(upload_finish, 'TRACKS_WAIT_S', 0.2)

    answer = await create(finish())

    assert refusal_of(answer)[:2] == (503, 'storage_unavailable')
    assert answer['HTTPResponse']['Header']['Retry-After'] == str(RETRY_AFTER_S)
    assert world.clips == []


@pytest.mark.asyncio
async def test_a_read_that_fails_for_another_reason_is_not_waited_for(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def unreadable() -> PhotoPathError:
        calls.append(1)
        return PhotoPathError(key='k', kind='failed', detail='exiftool')

    _pool(monkeypatch, unreadable)
    monkeypatch.setattr(upload_finish, 'TRACKS_WAIT_S', 5.0)

    answer = await create(finish())

    assert refusal_of(answer)[:2] == (503, 'storage_unavailable')
    assert calls == [1]
