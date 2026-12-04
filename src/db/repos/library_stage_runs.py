"""What a library stage still has to do: its photos with an open ledger row.

The three stages that have a job (places, meanings, people assignment) work from the ``analysis_ledger``:
a photo waits while its row for the stage's ledger kind is in a state the stage's job takes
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
    'SELECT kind, state, count(*) AS n FROM analysis_ledger '
    "WHERE project_id = :project AND kind = ANY(:kinds) AND state <> 'done' "
    'GROUP BY kind, state'
)


def open_counts(
    session: Session, project: uuid.UUID, ledger_kinds: Sequence[str]
) -> dict[tuple[str, str], int]:
    """Photos with an open row, by ``(ledger kind, state)``, in one statement; a pair with none is absent.
    The stage adds up the states its job takes (:attr:`~src.domain.queue_words.Stage.ledger_states`).
    A video with no ``face_grouping`` row yet is not counted: the people job never takes it (its faces
    come from the video analysis, whose backlog the queues answer states on its own line)."""
    rows = session.execute(_OPEN, {'project': project, 'kinds': sorted(ledger_kinds)})
    return {(r.kind, r.state): int(r.n) for r in rows}
