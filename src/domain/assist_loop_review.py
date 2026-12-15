"""The rules of the review queues of an assist loop (pure; research plan 09e section 7.3).

Two queues read the machine labels of one run. The *verify* queue shows each label with the class
the machine gave it, grouped by that class, the largest propagated nodes first and the least
agreeing node first, with a seeded 5 percent of the labels mixed in at random so that a precision
read from the answers is not biased by the priority order. The *blind audit* queue shows a seeded
uniform sample of the labels with no class at all, so the person's answer cannot follow the
machine's (automation bias, 09e section 4.5). The SQL that reads the labels lives in
:mod:`src.db.repos.assist_loop_record`; what a page is made of, how a decision is checked and what
the cursor carries between pages is decided here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Sequence

ReviewQueue = Literal['verify', 'blind_audit']
ReviewDecision = Literal['accept', 'correct', 'reject', 'skip']
Stream = Literal['priority', 'random']

MAX_DECISIONS: Final = 200
"""Decisions in one ``POST .../review``; the table's ``batch_size`` check is 1 to 200."""
MAX_ACTIVE_MS: Final = 600_000
"""Largest ``active_ms`` the table stores (its check); a longer one is a bug of the client."""
RANDOM_SHARE_PERCENT: Final = 5
BUCKETS: Final = 65_536
"""A label is in the random share when its seeded 16-bit hash is under :data:`RANDOM_CUT`."""
RANDOM_CUT: Final = math.ceil(BUCKETS * RANDOM_SHARE_PERCENT / 100)
BLIND_MIN: Final = 30
BLIND_SHARE: Final = 0.01
"""The blind-audit sample is at least :data:`BLIND_MIN` labels and about one percent of them."""

_CREDIT_PER_PRIORITY: Final = RANDOM_SHARE_PERCENT
_CREDIT_PER_RANDOM: Final = 100


def flag_salt(seed: int) -> str:
    """The salt of the hash that puts a label in the verify queue's random share."""
    return f'{seed}:verify-share:'


def order_salt(seed: int, queue: ReviewQueue) -> str:
    """The salt of the hash that orders the random share (verify) or the sample (blind audit)."""
    return f'{seed}:{queue}-order:'


def blind_sample_size(labels: int) -> int:
    """Labels in the blind-audit sample: at least :data:`BLIND_MIN`, about 1 percent, never more
    than there are."""
    return min(labels, max(BLIND_MIN, math.ceil(labels * BLIND_SHARE)))


@dataclass(frozen=True)
class Mixed[T]:
    """One page: the rows in served order, how many of each stream it used and the credit left."""

    rows: list[tuple[Stream, T]]
    used_priority: int
    used_random: int
    credit: int


def mix_page[T](
    priority: Sequence[T], random: Sequence[T], limit: int, credit: int = 0
) -> Mixed[T]:
    """Interleave the random share into the priority rows, one random row for every 20 priority
    rows (5 percent), whatever the page size: the ``credit`` that is left is carried in the cursor
    so a page of 10 still serves a random row every second page. When a stream runs dry the other
    one fills the page."""
    rows: list[tuple[Stream, T]] = []
    p = r = 0
    while len(rows) < limit and (p < len(priority) or r < len(random)):
        if r < len(random) and (credit >= _CREDIT_PER_RANDOM or p >= len(priority)):
            rows.append(('random', random[r]))
            r += 1
            credit = max(0, credit - _CREDIT_PER_RANDOM)
        else:
            rows.append(('priority', priority[p]))
            p += 1
            credit += _CREDIT_PER_PRIORITY
    return Mixed(rows, p, r, credit)


def decision_error(
    queue: ReviewQueue, decision: ReviewDecision, class_name: str | None
) -> str | None:
    """Why a decision body is not one the queue can take, or ``None``.

    Verify shows a class: ``accept`` takes it (a class name sent with it must be that class),
    ``correct`` names another. Blind audit shows none, so there is nothing to accept: the person
    names the class (``correct``), says no class fits (``reject``) or cannot tell (``skip``).
    """
    named = class_name is not None and bool(normalize_class_name(class_name))
    if decision in ('reject', 'skip') and class_name is not None:
        return f'a {decision} names no class'
    if decision == 'correct' and not named:
        return 'a correction names the class'
    if decision == 'accept' and queue == 'blind_audit':
        return 'the blind audit shows no class to accept; name the class with a correction'
    return None


def same_class(a: str | None, b: str | None) -> bool:
    """Class identity is the normalized name, never the spelling or an index."""
    return a is not None and b is not None and normalize_class_name(a) == normalize_class_name(b)


__all__ = [
    'BLIND_MIN',
    'BLIND_SHARE',
    'BUCKETS',
    'MAX_ACTIVE_MS',
    'MAX_DECISIONS',
    'RANDOM_CUT',
    'RANDOM_SHARE_PERCENT',
    'Mixed',
    'ReviewDecision',
    'ReviewQueue',
    'Stream',
    'blind_sample_size',
    'decision_error',
    'flag_salt',
    'mix_page',
    'order_salt',
    'same_class',
]
