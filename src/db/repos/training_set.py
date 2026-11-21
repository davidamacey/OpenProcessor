"""The training set's detector choice: the saved read, and the detector list with its counts.

Every function takes a session already inside ``project_tx`` and never commits. The choice is
never cached (about 30 uvicorn workers: a stale choice in one worker would export the wrong
objects); a read is one primary-key read of the project's settings row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.db.repos.settings import get_settings
from src.domain.training_choice import TrainingChoice, choice_from_document


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def read_choice(session: AsyncSession, project_id: uuid.UUID) -> TrainingChoice:
    """The project's saved choice. A project with no settings row is revision ``0``, every
    detector in. A stored document that does not parse raises ``TrainingChoiceInvalidError``."""
    row = await get_settings(session, project_id)
    if row is None:
        return TrainingChoice(0, ())
    return choice_from_document(row.training_set, row.revision)


class DetectorCount(NamedTuple):
    """One detector of a project: how many objects it gave a box to and how many of those a person
    labelled. ``capped`` means both counts stopped at the cap and are lower bounds."""

    name: str
    version: str
    n_objects: int
    n_labelled: int
    capped: bool


# One lateral subquery per analyser reads ix_item_state_detector for at most :cap rows. Rows of one
# name and version that differ only by config_sha256 are one detector, one id, one switch.
_DETECTORS = text(
    """
    SELECT a.name, a.version, sum(c.n_objects)::bigint AS n_objects,
           sum(c.n_labelled)::bigint AS n_labelled, bool_or(c.n_objects >= :cap) AS capped
    FROM analysers a
    CROSS JOIN LATERAL (
        SELECT count(*) AS n_objects,
               count(*) FILTER (WHERE t.class_validated AND NOT t.excluded) AS n_labelled
        FROM (
            SELECT s.class_validated, s.excluded FROM item_state s
            WHERE s.project_id = :project_id AND s.detector_analyser_id = a.analyser_id
            LIMIT :cap
        ) t
    ) c
    WHERE a.kind = 'detector' AND c.n_objects > 0
    GROUP BY a.name, a.version
    ORDER BY a.name, a.version
    """
)


async def detectors_with_counts(
    session: AsyncSession, project_id: uuid.UUID, cap: int
) -> list[DetectorCount]:
    """The detectors that gave objects to ``project_id``, each with its bounded counts, by name and
    version. Reads no ``detections`` row: the detector of an object is on its ``item_state`` row."""
    rows = await session.execute(_DETECTORS, {'project_id': project_id, 'cap': cap})
    return [DetectorCount(*row) for row in rows]
