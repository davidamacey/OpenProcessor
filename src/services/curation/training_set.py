"""Which detectors' objects are part of a project's training set: the list and the saved choice.

The list is the detectors that hold objects in the project's ``item_state`` plus the active ingest
profile's detectors with none yet. The choice is never cached (about 30 uvicorn workers: a stale
choice in one worker would export the wrong objects). When the active ingest profile cannot be
resolved the read and the save fail with ``IngestProfileUnresolvedError`` (the app answers 503
``config_store_unavailable``): never an empty or a partial list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.config import RevisionConflictError
from src.db.repos.settings import put_settings
from src.db.repos.training_set import DetectorCount, detectors_with_counts, read_choice
from src.db.session import project_tx
from src.domain.detector_ids import detector_id
from src.domain.display_names import model_display_name
from src.domain.list_totals import TOTAL_CAP
from src.domain.training_choice import (
    TrainingChoice,
    choice_document,
    choice_from_document,
    detector_ref,
)
from src.schemas.curation.training_set import TrainingSetDetector, TrainingSetResponse
from src.services.curation.ingest_detector import refreshed_ingest_profiles
from src.services.curation.ingest_detector_items import detector_identity


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class UnknownDetectorError(ValueError):
    """A detector id the project does not have: ``unknown`` ids, against the ``valid_ids`` it has."""

    def __init__(self, unknown: Sequence[str], valid_ids: Sequence[str]) -> None:
        self.unknown = list(unknown)
        self.valid_ids = list(valid_ids)
        super().__init__(f'unknown detector id(s): {", ".join(self.unknown)}')


async def _detectors(session: AsyncSession, project_id: uuid.UUID) -> list[DetectorCount]:
    """The statement's detectors plus the active profile's with no object yet, by name and version."""
    profile = await refreshed_ingest_profiles()
    found = await detectors_with_counts(session, project_id, TOTAL_CAP)
    known = {(row.name, row.version) for row in found}
    idle = {
        (name, version or '')
        for name, version in (detector_identity(entry) for entry in profile.detectors)
    } - known
    found.extend(DetectorCount(name, version, 0, 0, False) for name, version in idle)
    return sorted(found, key=lambda row: (row.name, row.version))


def _label(row: DetectorCount, versions_of_name: dict[str, int]) -> str:
    name = model_display_name(row.name)
    return f'{name} {row.version}' if versions_of_name[row.name] > 1 and row.version else name


def _entries(rows: Sequence[DetectorCount], choice: TrainingChoice) -> list[TrainingSetDetector]:
    off = {ref.id for ref in choice.excluded}
    versions_of_name: dict[str, int] = {}
    for row in rows:
        versions_of_name[row.name] = versions_of_name.get(row.name, 0) + 1
    entries = []
    for row in rows:
        id_ = detector_id(row.name, row.version)
        entries.append(
            TrainingSetDetector(
                id=id_,
                name=row.name,
                version=row.version,
                label=_label(row, versions_of_name),
                in_training_set=id_ not in off,
                n_objects=row.n_objects,
                n_labelled=row.n_labelled,
                counts_capped=row.capped,
            )
        )
    return entries


async def read_training_set(session: AsyncSession, project_id: uuid.UUID) -> TrainingSetResponse:
    """The project's detectors, each with its switch and counts, and the revision to send back."""
    async with project_tx(session, project_id):
        choice = await read_choice(session, project_id)
        rows = await _detectors(session, project_id)
    return TrainingSetResponse(revision=choice.revision, detectors=_entries(rows, choice))


async def save_choice(
    session: AsyncSession,
    project_id: uuid.UUID,
    excluded_ids: Sequence[str],
    *,
    expected_revision: int,
) -> TrainingChoice:
    """Switch the named detectors off and every other one on. An id the project does not have is
    :class:`UnknownDetectorError`; a stale revision is ``RevisionConflictError`` (the revision is
    the whole settings row's: a save of another setting makes this one stale too)."""
    async with project_tx(session, project_id):
        rows = await _detectors(session, project_id)
        valid = [detector_id(row.name, row.version) for row in rows]
        refs = [detector_ref(text) for text in excluded_ids]
        unknown = [ref.id for ref in refs if ref.id not in valid]
        if unknown:
            raise UnknownDetectorError(unknown, valid)
        saved = await put_settings(
            session,
            project_id,
            expected_revision=expected_revision,
            changes={'training_set': choice_document(refs)},
        )
    return choice_from_document(saved.training_set, saved.revision)


__all__ = ['RevisionConflictError', 'UnknownDetectorError', 'read_training_set', 'save_choice']
