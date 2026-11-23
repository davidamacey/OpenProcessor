"""Page ``page`` of a list the wire pages by number, resolved by a keyset walk (ruling M7).

The core wire keeps ``page`` and ``size`` on ``/clusters/{index}/{cluster_id}`` and
``/query/duplicates``. The database never gets an ``OFFSET``: the rows before the page are walked
in bounded chunks, each starting after the last key of the one before, and the page is read after
the last of them. Depth is capped, so a request costs at most ``MAX_DEPTH / WALK_CHUNK`` key reads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

MAX_DEPTH = 10_000
"""``page * size`` stops here; a deeper page is a 400."""
WALK_CHUNK = 2_000
"""Rows skipped by one key read of the walk."""


def require_depth(page: int, size: int) -> None:
    """Refuse a page that starts beyond :data:`MAX_DEPTH` rows."""
    if page * size > MAX_DEPTH:
        raise RequestRejectedError(
            400,
            f'page {page} of size {size} starts beyond the first {MAX_DEPTH} rows; '
            'narrow the list instead of paging that deep',
        )


async def keyset_page[Row, Cursor](
    fetch: Callable[[Cursor | None, int], Awaitable[list[Row]]],
    cursor_of: Callable[[Row], Cursor],
    *,
    page: int,
    size: int,
) -> list[Row]:
    """The rows of page ``page`` (0-based); ``fetch(after, limit)`` returns the next ``limit``
    rows after the cursor ``after`` in the list's index order, ``cursor_of`` is a row's cursor."""
    require_depth(page, size)
    after: Cursor | None = None
    remaining = page * size
    while remaining > 0:
        take = min(WALK_CHUNK, remaining)
        rows = await fetch(after, take)
        if len(rows) < take:
            return []
        after = cursor_of(rows[-1])
        remaining -= take
    return await fetch(after, size)
