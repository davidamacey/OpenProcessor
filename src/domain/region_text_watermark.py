"""When a project's readings are newer than its last vote (pure).

The vote sweep does not wait for a flag that every write would have to set. It reads a *mark*, the
highest key of the stored readings, and compares it with two marks kept in the project's state: the
one it last *saw* and the one the last vote covered (*voted*). A mark is ``(box_key, run_us)``: the
highest ``box_key`` of ``box_texts`` (a new object was read) and the start of the latest reader run
that is not a vote, in microseconds (a re-read began). A reading rewritten in place moves neither
key, so the sweep also waits for the region stage to drain (:func:`decide`, ``pending``): a re-read
queues its items, and the rewritten readings are final only when none is pending.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from typing import Any

Mark = tuple[int, int]
EMPTY: Mark = (0, 0)
SETTLE_S = 30
"""Seconds the mark must stay unchanged before a vote starts."""


class Step(StrEnum):
    """What the sweep does for one project."""

    IDLE = 'idle'
    OBSERVE = 'observe'
    START = 'start'


def mark_of(value: Any, name: str) -> Mark:
    """The mark stored under ``name`` in the state document, ``EMPTY`` when absent or malformed."""
    raw = value.get(name) if isinstance(value, dict) else None
    if (
        isinstance(raw, list)
        and len(raw) == 2
        and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in raw)
    ):
        return raw[0], raw[1]
    return EMPTY


def is_newer(current: Mark, voted: Mark) -> bool:
    """Whether any part of ``current`` is past ``voted``. A lower mark (readings erased) is not."""
    return any(c > v for c, v in zip(current, voted, strict=True))


def decide(
    value: Any,
    updated_at: dt.datetime | None,
    current: Mark,
    *,
    pending: bool,
    now: dt.datetime,
) -> Step:
    """The sweep's step: ``IDLE`` when the last vote covered ``current``; ``OBSERVE`` when
    ``current`` is not the mark the sweep saw (note it, the settle time starts now); ``START`` when
    it has been the same for :data:`SETTLE_S` and the region stage has nothing pending.
    ``updated_at`` is when the state row last changed (``None``: there is no row)."""
    if not is_newer(current, mark_of(value, 'voted')):
        return Step.IDLE
    if updated_at is None or mark_of(value, 'seen') != current:
        return Step.OBSERVE
    if pending or (now - updated_at) < dt.timedelta(seconds=SETTLE_S):
        return Step.IDLE
    return Step.START


def with_mark(value: Any, name: str, mark: Mark) -> dict[str, Any]:
    """The state document with ``name`` set to ``mark``; the other mark is kept."""
    return {**(value if isinstance(value, dict) else {}), name: list(mark)}
