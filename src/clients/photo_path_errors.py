"""What a photo-path call can raise, and the value of one item that failed.

An item that fails is a :class:`PhotoPathError` value in the answer list; a call the front cannot
take at all raises :class:`PhotoPathUnavailableError`. This module imports nothing of the client, so
the client and the answer parser both import it.
"""

from __future__ import annotations

from dataclasses import dataclass


BUSY_DETAIL = 'busy'
"""The ``detail`` of a ``failed`` item the front's ExifTool pool refused for want of a free slot
(``engine/crates/op_api/src/photo_path/items.rs`` ``pool_failure``)."""


class PhotoPathCallError(RuntimeError):
    """The front answered a call in a way this client cannot use (a refused or malformed call)."""


class PhotoPathRefusedError(PhotoPathCallError):
    """The front refused a call as a whole with a 409 and a code (``store_not_local``,
    ``store_not_one_mount``): the store cannot do what the call asks, whatever is retried."""

    def __init__(self, call: str, code: str, message: str) -> None:
        super().__init__(f'photo-path {call} refused ({code}): {message}')
        self.code = code
        self.message = message


class PhotoPathUnavailableError(RuntimeError):
    """The front could not take the call: unreachable, a timeout, or a 503 after the bounded retries."""


@dataclass(frozen=True)
class PhotoPathError:
    """What went wrong for one item of a call: the front's ``kind`` and ``detail``."""

    key: str
    kind: str
    detail: str

    @property
    def busy(self) -> bool:
        """The front's ExifTool pool had no free slot (``pool_failure``'s ``failed`` / ``busy``): the same call
        succeeds when a read ahead of it ends."""
        return self.kind == 'failed' and self.detail == BUSY_DETAIL
