"""The folder tree's statements: one level of folders (F1) and the counts of a page of them (F2).

A folder is a prefix of ``photos.storage_key``; there is no folder table. Both statements compare
``storage_key COLLATE "C"`` over ``ix_photos_storage_key_c (project_id, storage_key COLLATE "C",
photo_key)``: the database collation is linguistic, so only the ``C`` collation makes the keys of a folder
contiguous (PostgreSQL 18, 23.2 collation support and 11.10 operator classes; the family
:mod:`src.db.queries.library_filter.folders` explains the rest).

F1 is a loose index scan (https://wiki.postgresql.org/wiki/Loose_indexscan, a recursive CTE,
https://www.postgresql.org/docs/18/queries-with.html): the first key below the folder that sits in a
subfolder gives that subfolder's name, and the next probe starts at the first key above the whole
subfolder (``<folder>/<name>`` followed by ``0``, the character after ``/``), so a subfolder of 200,000
photos costs one probe. A photo directly in the folder is stepped over by the probe's own filter, inside
one index range read. F2 counts each child of a page with one index-only range read capped at
``cap + 1`` entries, and asks whether it has a subfolder, in one statement for the page.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, Text, bindparam, text

from src.db.queries.totals import rows_in_budget


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# the character after ``/``: the first key above every key of the folder ``<name>/``
AFTER_SLASH = '0'

CHILD_NAMES = text(
    """
    WITH RECURSIVE kids(n, seg) AS (
      (SELECT 1, split_part(substr(p.storage_key, CAST(:cut AS integer)), '/', 1)
       FROM photos p
       WHERE p.project_id = :project
         AND p.storage_key COLLATE "C" >= CAST(:low AS text)
         AND p.storage_key COLLATE "C" < CAST(:high AS text)
         AND strpos(substr(p.storage_key, CAST(:cut AS integer)), '/') > 0
       ORDER BY p.storage_key COLLATE "C"
       LIMIT 1)
      UNION ALL
      SELECT kids.n + 1, split_part(substr(nx.storage_key, CAST(:cut AS integer)), '/', 1)
      FROM kids
      CROSS JOIN LATERAL (
        SELECT p.storage_key
        FROM photos p
        WHERE p.project_id = :project
          AND p.storage_key COLLATE "C" >= CAST(:base AS text) || kids.seg || CAST(:after_slash AS text)
          AND p.storage_key COLLATE "C" < CAST(:high AS text)
          AND strpos(substr(p.storage_key, CAST(:cut AS integer)), '/') > 0
        ORDER BY p.storage_key COLLATE "C"
        LIMIT 1
      ) nx
      WHERE kids.n < :limit
    )
    SELECT seg FROM kids ORDER BY n
    """  # nosec B608  constants only; every value is bound
)

CHILD_COUNTS = text(
    """
    SELECT t.ord, c.n, h.has_children
    FROM unnest(CAST(:lows AS text[]), CAST(:highs AS text[])) WITH ORDINALITY AS t(low, high, ord)
    CROSS JOIN LATERAL (
      SELECT count(*) AS n FROM (
        SELECT 1 FROM photos p
        WHERE p.project_id = :project
          AND p.storage_key COLLATE "C" >= t.low AND p.storage_key COLLATE "C" < t.high
        LIMIT :cap_plus
      ) q
    ) c
    CROSS JOIN LATERAL (
      SELECT EXISTS (
        SELECT 1 FROM photos p
        WHERE p.project_id = :project
          AND p.storage_key COLLATE "C" >= t.low AND p.storage_key COLLATE "C" < t.high
          AND strpos(substr(p.storage_key, length(t.low) + 1), '/') > 0
      ) AS has_children
    ) h
    ORDER BY t.ord
    """  # nosec B608  constants only; every value is bound
).bindparams(bindparam('lows', type_=ARRAY(Text())), bindparam('highs', type_=ARRAY(Text())))


@dataclass(frozen=True)
class FolderCount:
    """How many photos a folder holds below it (``n``, stopped at ``cap + 1``) and whether it has a
    subfolder."""

    n: int
    has_children: bool


async def child_names(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    base: str,
    after: str | None,
    high: str,
    limit: int,
) -> list[str]:
    """The names of the subfolders of the folder ``base`` (its key prefix, ending in ``/``) in byte
    order, after the folder named ``after``, at most ``limit``. ``high`` is the end of ``base``'s range."""
    low = base if after is None else base + after + AFTER_SLASH
    rows = await session.execute(
        CHILD_NAMES,
        {
            'project': project_id,
            'cut': len(base) + 1,
            'low': low,
            'high': high,
            'base': base,
            'after_slash': AFTER_SLASH,
            'limit': limit,
        },
    )
    return [str(r[0]) for r in rows.all()]


async def folder_counts(
    session: AsyncSession,
    project_id: uuid.UUID,
    ranges: Sequence[tuple[str, str]],
    *,
    cap_plus: int,
    budget_ms: int,
) -> list[FolderCount] | None:
    """For each ``(low, high)`` key range in order: its photo count (stopped at ``cap_plus``) and
    whether a subfolder lies in it, or ``None`` when the statement ran over ``budget_ms``."""
    rows = await rows_in_budget(
        session,
        CHILD_COUNTS,
        {
            'project': project_id,
            'lows': [low for low, _ in ranges],
            'highs': [high for _, high in ranges],
            'cap_plus': cap_plus,
        },
        budget_ms,
    )
    return None if rows is None else [FolderCount(int(r[1]), bool(r[2])) for r in rows]
