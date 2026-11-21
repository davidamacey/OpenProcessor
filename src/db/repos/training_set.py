"""The training set's detector choice: the saved read, and the detector list with its counts.

Every function takes a session already inside ``project_tx`` and never commits. The choice is
never cached (about 30 uvicorn workers: a stale choice in one worker would export the wrong
objects); a read is one primary-key read of the project's settings row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
