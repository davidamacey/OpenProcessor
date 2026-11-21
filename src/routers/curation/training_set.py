"""Curation router sub-module: which detectors' objects are part of the training set.

``GET {P}/training_set`` lists the project's detectors with their switch and counts;
``PUT {P}/training_set/detectors`` saves the detectors switched off. The choice is saved per
project and shares the settings revision with every other setting.
"""

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.training_set import (
    TrainingSetDetectorsUpdate,
    TrainingSetResponse,
    TrainingSetSaved,
)
from src.services.curation import training_set as service
from src.services.curation.training_set import RevisionConflictError, UnknownDetectorError


@router.get('/training_set', response_model=TrainingSetResponse, tags=['Training set'])
async def get_training_set_route(session: DbSessionDep) -> TrainingSetResponse:
    """The detectors of the project, whether each one's objects are in the training set, and how
    many objects and labelled objects each holds."""
    return await service.read_training_set(session, current_project_id())


@router.put('/training_set/detectors', response_model=TrainingSetSaved, tags=['Training set'])
async def put_training_set_detectors_route(
    body: TrainingSetDetectorsUpdate, session: DbSessionDep
) -> TrainingSetSaved:
    """Switch the listed detectors off and every other one on (422 `invalid_request` for an id the
    project does not have, 409 `revision_conflict` on a stale `expected_revision`)."""
    try:
        saved = await service.save_choice(
            session,
            current_project_id(),
            body.excluded_detectors,
            expected_revision=body.expected_revision,
        )
    except UnknownDetectorError as exc:
        raise api_error(422, 'invalid_request', str(exc), valid_ids=exc.valid_ids) from exc
    except RevisionConflictError as exc:
        raise api_error(409, 'revision_conflict', f'settings changed: {exc}') from exc
    return TrainingSetSaved(
        revision=saved.revision, excluded_detectors=[ref.id for ref in saved.excluded]
    )
