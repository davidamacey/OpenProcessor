"""What a target's run rows say, for the prune: which runs succeeded and which failed. The rest of
``backup_runs`` is :mod:`backup_runs`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


R16_RUN_ROWS_SQL: Final = text(
    "SELECT run_id, status FROM backup_runs WHERE target_key = :target_key AND kind = 'backup' "
    "AND status IN ('succeeded', 'partial', 'failed') AND forgotten_at IS NULL"
)
"""R16, how each of a target's runs the repository may still hold ended (``ix_backup_runs_target``): the prune
keeps what succeeded and removes what failed, a killed run too (its row records no dump)."""


@dataclass(frozen=True)
class RunRows:
    """The run ids of a target's rows: ``good`` succeeded or partial, ``failed``."""

    good: frozenset[uuid.UUID]
    failed: frozenset[uuid.UUID]


async def run_rows(session: AsyncSession, target_key: int) -> RunRows:
    """R16."""
    rows = (await session.execute(R16_RUN_ROWS_SQL, {'target_key': target_key})).all()
    return RunRows(
        good=frozenset(r.run_id for r in rows if r.status != 'failed'),
        failed=frozenset(r.run_id for r in rows if r.status == 'failed'),
    )
