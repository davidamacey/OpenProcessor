"""The kept data sizes of a project (``project_data_sizes``, written by ``src/db/size_counters.py``).

Every function takes a session already inside ``project_tx``. A read sums the slot rows of a
``(project, kind)`` on the primary key. The reconcile reads recount a counted table in windows of its
key and the correction is added to slot 0, so it composes with the writers' own additions.

``kind`` is the table's name: ``items``, ``text_lines`` or the unqualified name of a vector table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

from sqlalchemy import text

from src.db.size_counters import ROW_SIZES, VECTOR_ROW_SIZE
from src.db.vector_names import checked_table


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SHARED_KEYS: Final = {'items': 'item_key', 'text_lines': 'line_key'}
"""The key column of each shared counted table (its primary key: a window is a range of it)."""
VECTOR_KEY: Final = 'subject_key'


class Size(NamedTuple):
    bytes: int
    rows: int


SUMS_SQL = text(
    'SELECT kind, sum(bytes)::bigint AS bytes, sum(rows)::bigint AS rows FROM project_data_sizes '
    'WHERE project_id = :project AND kind = ANY(CAST(:kinds AS text[])) GROUP BY kind'
)
KINDS_SQL = text('SELECT DISTINCT kind FROM project_data_sizes WHERE project_id = :project')
INDEX_BYTES_SQL = text(
    'SELECT t.name, coalesce(pg_indexes_size(to_regclass(t.name)), 0)::bigint AS bytes '
    'FROM unnest(CAST(:names AS text[])) AS t(name)'
)
CORRECT_SQL = text(
    'INSERT INTO project_data_sizes AS d (project_id, kind, slot, bytes, rows) '
    'VALUES (:project, :kind, 0, :bytes, :rows) '
    'ON CONFLICT (project_id, kind, slot) DO UPDATE '
    'SET bytes = d.bytes + EXCLUDED.bytes, rows = d.rows + EXCLUDED.rows'
)
FORGET_SQL = text('DELETE FROM project_data_sizes WHERE project_id = :project AND kind = :kind')


def counted_table(kind: str) -> tuple[str, str, str]:
    """``(qualified table, key column, row size)`` of a kind; refuses a name that is neither a shared
    counted table nor a vector table's (the name goes into a statement)."""
    if kind in SHARED_KEYS:
        return kind, SHARED_KEYS[kind], ROW_SIZES[kind]
    return checked_table(f'vec.{kind}'), VECTOR_KEY, VECTOR_ROW_SIZE


async def sizes_of(
    session: AsyncSession, project_id: uuid.UUID, kinds: Sequence[str]
) -> dict[str, Size]:
    """The kept ``(bytes, rows)`` of each kind (zero for one with no counter row yet)."""
    rows = await session.execute(SUMS_SQL, {'project': project_id, 'kinds': list(kinds)})
    found = {r.kind: Size(int(r.bytes), int(r.rows)) for r in rows}
    return {kind: found.get(kind, Size(0, 0)) for kind in kinds}


async def index_bytes(session: AsyncSession, names: Sequence[str]) -> dict[str, int]:
    """``pg_indexes_size`` of each named relation (0 for one that does not exist): one catalogue read."""
    rows = await session.execute(INDEX_BYTES_SQL, {'names': list(names)})
    return {r.name: int(r.bytes) for r in rows}


async def kept_kinds(session: AsyncSession, project_id: uuid.UUID) -> list[str]:
    """The kinds the project has counter rows for."""
    return [r.kind for r in await session.execute(KINDS_SQL, {'project': project_id})]


async def tables_present(session: AsyncSession, kinds: Sequence[str]) -> list[str]:
    """The kinds whose table exists (a space made before its table, or one retired, has none)."""
    pairs = [(kind, counted_table(kind)[0]) for kind in kinds]
    if not pairs:
        return []
    rows = await session.execute(
        text(
            'SELECT t.kind FROM unnest(CAST(:kinds AS text[]), CAST(:tables AS text[])) AS t(kind, name) '
            'WHERE to_regclass(t.name) IS NOT NULL'
        ),
        {'kinds': [k for k, _ in pairs], 'tables': [t for _, t in pairs]},
    )
    return [r.kind for r in rows]


async def key_span(session: AsyncSession, kind: str) -> tuple[int, int] | None:
    """The smallest and largest key of a counted table (two index probes); ``None`` when it is empty."""
    table, key, _size = counted_table(kind)
    row = (
        await session.execute(text(f'SELECT min({key}), max({key}) FROM {table}'))  # nosec B608  validated name
    ).one()
    return None if row[0] is None else (int(row[0]), int(row[1]))


async def recount_window(
    session: AsyncSession, project_id: uuid.UUID, kind: str, *, low: int, high: int
) -> Size:
    """The summed logical row size and the count of the project's rows with ``low <= key < high``."""
    table, key, row_size = counted_table(kind)
    row = (
        await session.execute(
            text(
                f'SELECT coalesce(sum({row_size}), 0)::bigint, count(*) FROM {table} r '  # nosec B608  constants and validated names
                f'WHERE r.{key} >= :low AND r.{key} < :high AND r.project_id = :project'
            ),
            {'low': low, 'high': high, 'project': project_id},
        )
    ).one()
    return Size(int(row[0]), int(row[1]))


async def add_correction(
    session: AsyncSession, project_id: uuid.UUID, kind: str, delta: Size
) -> None:
    """Add ``delta`` to slot 0: what a recount found beyond (or short of) the kept counters."""
    await session.execute(
        CORRECT_SQL,
        {'project': project_id, 'kind': kind, 'bytes': delta.bytes, 'rows': delta.rows},
    )


async def forget_kind(session: AsyncSession, project_id: uuid.UUID, kind: str) -> None:
    """Drop the counter rows of a kind whose table is gone."""
    await session.execute(FORGET_SQL, {'project': project_id, 'kind': kind})
