"""A Live clip's stream facts are read through the front's small ExifTool pool: a burst waits for a slot.

The front's ``tracks`` pool admits ``pool size + 4 x pool size`` calls and answers any more with ``failed``/``busy``
at once, so 13 clips read together saw the sixth and later refused after their whole transfer (install of 12 Dec). The
read waits for a slot a bounded time (tenacity ``stop_after_delay``, the pattern the photo-path client already uses
for its own retries) and only past the bound answers ``busy``, which the processing job holds the row up for. The pool
here is the front's rule in miniature; what the job does with each answer is ``tests/phone/test_upload_process_offline.py``.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

import pytest

from phone._upload_world import CLIP_TRACKS
from src.clients.photo_path_errors import PhotoPathError
from src.services.phone import upload_tracks


if TYPE_CHECKING:
    from collections.abc import Callable

POOL_SIZE = 1
ADMITTED = (
    POOL_SIZE + POOL_SIZE * 4
)  # the front's admission semaphore: the 6th concurrent call is refused
READ_S = 0.02
BUSY = PhotoPathError(key='k', kind='failed', detail='busy')


@pytest.fixture(autouse=True)
def _quick_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload_tracks, 'TRACKS_RETRY_BASE_S', 0.01)
    monkeypatch.setattr(upload_tracks, 'TRACKS_RETRY_MAX_S', 0.05)


def _pool(monkeypatch: pytest.MonkeyPatch, answer: Callable[[], Any]) -> list[int]:
    """Replace ``tracks`` by the front's rule: one reader at a time, ``ADMITTED`` calls at once, the rest ``busy``."""
    inside = [0]
    peak = [0]
    reader = asyncio.Semaphore(POOL_SIZE)

    class Client:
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

    monkeypatch.setattr(upload_tracks.photo_path, 'get_photo_path_client', lambda: Client())
    return peak


@pytest.mark.asyncio
async def test_a_burst_larger_than_the_pools_admission_all_finish_within_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peak = _pool(monkeypatch, lambda: CLIP_TRACKS)
    monkeypatch.setattr(upload_tracks, 'TRACKS_WAIT_S', 5.0)
    started = time.monotonic()

    reads = await asyncio.gather(
        *(upload_tracks.tracks_when_a_slot_is_free('k', 10) for _ in range(ADMITTED + 8))
    )

    assert time.monotonic() - started < 5.0
    assert peak[0] == ADMITTED, 'the burst did reach the pool admission, so the retry was needed'
    assert reads == [CLIP_TRACKS] * len(reads)


@pytest.mark.asyncio
async def test_a_pool_that_stays_busy_past_the_bound_answers_its_last_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pool(monkeypatch, lambda: BUSY)
    monkeypatch.setattr(upload_tracks, 'TRACKS_WAIT_S', 0.2)

    read = await upload_tracks.tracks_when_a_slot_is_free('k', 10)

    assert isinstance(read, PhotoPathError)
    assert read.busy


@pytest.mark.asyncio
async def test_a_read_that_fails_for_another_reason_is_not_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def unreadable() -> PhotoPathError:
        calls.append(1)
        return PhotoPathError(key='k', kind='failed', detail='exiftool')

    _pool(monkeypatch, unreadable)
    monkeypatch.setattr(upload_tracks, 'TRACKS_WAIT_S', 5.0)

    read = await upload_tracks.tracks_when_a_slot_is_free('k', 10)

    assert isinstance(read, PhotoPathError)
    assert not read.busy
    assert calls == [1]
