"""A Live clip's stream facts through the front's ``tracks`` read, asked again while its ExifTool pool is full.

The front admits only a few ``tracks`` calls at once and answers the rest ``busy`` at once, so a burst of clips
(13 of one Live album) would all be refused after their whole transfer, or all held up. The read waits for a slot a
bounded time (tenacity ``stop_after_delay``, ``wait_exponential_jitter``: https://tenacity.readthedocs.io/en/stable/);
past the bound the last ``busy`` answer is returned and the caller decides (the upload hook told the phone to retry,
the processing job holds the row up).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from tenacity import AsyncRetrying, retry_if_result, stop_after_delay, wait_exponential_jitter

from src.clients import photo_path
from src.clients.photo_path_errors import PhotoPathError


if TYPE_CHECKING:
    from src.domain.gps_track import FileTracks

TRACKS_WAIT_S: Final = 20.0
"""How long a clip waits for a free slot of the front's ``tracks`` pool."""
TRACKS_RETRY_BASE_S: Final = 0.1
TRACKS_RETRY_MAX_S: Final = 2.0


async def tracks_when_a_slot_is_free(key: str, size: int) -> FileTracks | PhotoPathError:
    """The front's ``tracks`` read of the kept file ``key``, asked again with a jittered backoff while it answers
    ``busy``, up to :data:`TRACKS_WAIT_S`; the last answer when the bound passes."""
    retrying = AsyncRetrying(
        retry=retry_if_result(lambda read: isinstance(read, PhotoPathError) and read.busy),
        stop=stop_after_delay(TRACKS_WAIT_S),
        wait=wait_exponential_jitter(multiplier=TRACKS_RETRY_BASE_S, max=TRACKS_RETRY_MAX_S),
        retry_error_callback=lambda state: state.outcome.result() if state.outcome else None,
    )

    async def read() -> FileTracks | PhotoPathError:
        return await photo_path.get_photo_path_client().tracks(key, size)

    return await retrying(read)
