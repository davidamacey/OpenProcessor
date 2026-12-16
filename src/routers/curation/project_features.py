"""``{project}/settings/features``: a project's curation features and labelling words (plan 25 card E8).

Thin adapters over :mod:`src.services.curation.project_features`. A ``PATCH`` changes the fields it sends and keeps the
others; a stale ``expected_revision`` is 409 ``revision_conflict`` and a value outside its bounds is 422 naming the field.
``GET,PUT /curation/settings`` (the strategy defaults) is another route.
"""

from __future__ import annotations

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import project_tx
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.project_features import ProjectFeaturesAnswer, ProjectFeaturesPatch
from src.services.curation import project_features
from src.services.curation.project_features import UnreadableProjectFeaturesError


TAG = 'Project features'


def _unreadable(exc: UnreadableProjectFeaturesError) -> Exception:
    """500 `project_features_unreadable` naming the fields that do not validate (never a value), with the revision a
    repairing `PATCH` sends back."""
    return api_error(
        500,
        'project_features_unreadable',
        str(exc),
        current_revision=exc.revision,
    )


@router.get('/settings/features', response_model=ProjectFeaturesAnswer, tags=[TAG])
async def get_project_features(session: DbSessionDep) -> ProjectFeaturesAnswer:
    """The project's features with their defaults while nothing is saved, the revision to send back, and the words and
    options the Features screen shows."""
    project_id = current_project_id()
    try:
        async with project_tx(session, project_id):
            return project_features.answer(await project_features.read_loaded(session, project_id))
    except UnreadableProjectFeaturesError as exc:
        raise _unreadable(exc) from exc


@router.patch('/settings/features', response_model=ProjectFeaturesAnswer, tags=[TAG])
async def patch_project_features(
    session: DbSessionDep, body: ProjectFeaturesPatch
) -> ProjectFeaturesAnswer:
    """Change the features sent: a field left out keeps its stored value, and the merged document is validated whole.
    409 `revision_conflict` when `expected_revision` is not the stored revision; 422 for a value outside its bounds."""
    try:
        return project_features.answer(
            await project_features.save(session, current_project_id(), body)
        )
    except UnreadableProjectFeaturesError as exc:
        raise _unreadable(exc) from exc
