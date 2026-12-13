"""Keyset cursor walking for a scroll step: read page after page by the answer's own ``next_cursor``.

Every paged route of the contract takes ``cursor`` and answers ``next_cursor`` (``null`` on the last page), so a user scrolls
by feeding the answer back, never by guessing offsets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def next_cursor(answer: object) -> str | None:
    """The cursor that continues the scroll, or ``None`` at the end or when the answer has none."""
    if not isinstance(answer, dict):
        return None
    cursor = answer.get('next_cursor')
    return cursor if isinstance(cursor, str) and cursor else None


def walk(
    fetch: Callable[[dict[str, str]], Any],
    params: dict[str, str],
    *,
    pages: int,
) -> Iterator[Any]:
    """Yield the first page and up to ``pages`` further ones; stop at the last page (a repeated cursor ends it too)."""
    seen: set[str] = set()
    current = dict(params)
    for index in range(pages + 1):
        answer = fetch(current)
        yield answer
        cursor = next_cursor(answer)
        if index == pages or cursor is None or cursor in seen:
            return
        seen.add(cursor)
        current = {**params, 'cursor': cursor}


def harvest_ids(answer: object, key: str, *, limit: int = 200) -> list[str]:
    """Values of ``key`` found anywhere in an answer (lists of objects included), at most ``limit``, in order, distinct."""
    found: list[str] = []
    stack: list[object] = [answer]
    while stack and len(found) < limit:
        node = stack.pop(0)
        if isinstance(node, dict):
            value = node.get(key)
            if (
                isinstance(value, (str, int))
                and not isinstance(value, bool)
                and str(value) not in found
            ):
                found.append(str(value))
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return found[:limit]
