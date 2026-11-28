"""What a library stage still has to do: its photos with an open ledger row.

The three stages that have a job (places, meanings, people assignment) work from the ``analysis_ledger``:
a photo waits while its row for the stage's ledger kind is ``pending`` or ``failed``
(``ix_analysis_ledger_open``: project, kind, photo, the rows that are not ``done``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.orm import Session

_OPEN = text(
    'SELECT kind, count(*) AS n FROM analysis_ledger '
    "WHERE project_id = :project AND kind = ANY(:kinds) AND state <> 'done' "
    "AND state IN ('pending', 'failed') GROUP BY kind"
)


def open_counts(
    session: Session, project: uuid.UUID, ledger_kinds: Sequence[str]
) -> dict[str, int]:
    """Photos with an open row, by ledger kind, in one statement; a kind with none is absent."""
    rows = session.execute(_OPEN, {'project': project, 'kinds': sorted(ledger_kinds)})
    return {r.kind: int(r.n) for r in rows}
