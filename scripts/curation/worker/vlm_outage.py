"""The pause after a project's VLM call got no usable answer (the endpoint does not answer, or
refuses it: a bad key, no credit, an unknown model), in the region worker and the VLM worker.

The items stay pending, so without a pause a producer would fetch them and send them again at
once, without end. While a project waits, its worker does not fetch it and releases what is
already queued without calling; the first call after the pause is the probe. The pause starts at
the poll interval and doubles per failed probe.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

MAX_PAUSE_S = 60.0


@dataclass(frozen=True)
class _Pause:
    length_s: float
    until: float
    reason: str


class VlmOutage:
    """The pauses of the projects whose last combined call failed."""

    def __init__(self, first_s: float = 5.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._first_s = first_s
        self._clock = clock
        self._pauses: dict[str, _Pause] = {}

    def failed(self, slug: str, reason: str) -> None:
        """Start the next pause; a call that was already in flight does not lengthen this one."""
        if self.waiting(slug):
            return
        last = self._pauses.get(slug)
        length = min(max(self._first_s, last.length_s * 2 if last else 0.0), MAX_PAUSE_S)
        self._pauses[slug] = _Pause(length, self._clock() + length, reason)

    def recovered(self, slug: str) -> None:
        self._pauses.pop(slug, None)

    def waiting(self, slug: str) -> bool:
        pause = self._pauses.get(slug)
        return pause is not None and self._clock() < pause.until

    def last_reason(self, slug: str) -> str | None:
        """Why the last call of ``slug`` failed, also after its pause ended."""
        pause = self._pauses.get(slug)
        return pause.reason if pause else None

    def reason(self) -> str | None:
        """Why projects are held back, for the worker's heartbeat; ``None`` when none is."""
        held = [f'project {slug}: {p.reason}' for slug, p in self._pauses.items()]
        return '; '.join(held) or None
