"""An in-memory stand-in for the near-duplicate pending writes, for the offline tier."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass
class PendingCalls:
    """Every pending write a test made: ``(level, sorted ids, reason)``."""

    calls: list[tuple[str, list[str], str]] = field(default_factory=list)

    async def enqueue_pending_bound(
        self, level: str, member_ids: Iterable[str], reason: str
    ) -> int:
        ids = sorted(member_ids)
        if ids:
            self.calls.append((level, ids, reason))
        return len(ids)
