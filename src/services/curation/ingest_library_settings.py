"""The recipe of the bound project: its stored processing choice (narrowed by the request) and, for
a library, its settings.

Kept apart from :mod:`~src.services.curation.ingest_service_factory`, which reaches the running app
(``src.main``): the ingest and dataset-import workers need only this, and must not pull the whole app,
and with it the vector role, into their import graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.config.project_context import current_project, current_project_id
from src.db.session import async_session_factory
from src.domain.processing_choice import narrow
from src.domain.stage_choice import ChoiceError
from src.services.curation import processing_store
from src.services.curation.ingest_recipe import curation_recipe
from src.services.curation.pose_model import require_pose_model
from src.services.library.encoder_choice import encoder_for
from src.services.library.settings import values_of
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.processing_choice import ProcessingChoice, ProcessingStage
    from src.schemas.curation.processing import StageOverride
    from src.services.curation.ingest_recipe import IngestRecipe
    from src.services.curation.processing_store import StoredProcessing


#: Distinct stage sets one upload request may carry: each set is its own ingest call, so a
#: request that names more is refused before any photo is kept.
MAX_STAGE_SETS_PER_REQUEST = 8
TOO_MANY_STAGE_SETS = (
    'One upload can use at most {limit} different task sets, and this one names {sets}. '
    'Split it into more than one upload.'
)


async def _stored_choice() -> StoredProcessing:
    """The bound project's stored choice, read in a short transaction of its own (409 for a stored
    choice that breaks the rules: never repaired, a person writes a new one)."""
    async with async_session_factory()() as session:
        try:
            return await processing_store.read(
                session, current_project_id(), current_project().record.kind
            )
        except processing_store.StoredChoiceInvalidError as exc:
            raise processing_store.refused(exc.error, 409) from exc


def _narrowed(choice: ProcessingChoice, stages: StageOverride | None) -> ProcessingChoice:
    if stages is None:
        return choice
    try:
        return narrow(choice, stages.stated(), faces_enabled=faces_enabled()).choice
    except ChoiceError as err:
        raise processing_store.refused(err) from err


def _recipe_of(stored: StoredProcessing, choice: ProcessingChoice) -> IngestRecipe:
    record = current_project().record
    if record.kind != 'library':
        return curation_recipe(None, choice)
    values = values_of(stored.row.library if stored.row else {})
    return curation_recipe(encoder_for(record, values), choice, values)


async def project_recipe(stages: StageOverride | None = None) -> IngestRecipe:
    """The ingest recipe of the bound project: the choice it stored (``full`` until a person picks
    one), narrowed by ``stages`` when the request carries an override, the project's encoders, and
    for a library its settings (face switch, encoder), all read once in a short transaction of their
    own.

    Every path that builds a :class:`CurationIngestService` for a project (the request, the ingest
    worker, the dataset import, the bulk runner) takes its recipe from here, so no ingest runs on a
    default and a stage a person turned off is never run.

    Raises:
        RequestRejectedError: 409 ``processing_invalid`` for a stored choice that breaks the rules
            (never repaired: a person writes a new one) or that runs ``pose`` while its model is not
            installed (reason ``model_missing``); 422 ``processing_invalid`` for an override
            that turns on a stage the choice has off.
    """
    stored = await _stored_choice()
    choice = _narrowed(stored.choice, stages)
    if choice.runs('pose'):
        await require_pose_model()
    return _recipe_of(stored, choice)


async def project_recipes(
    stages: StageOverride | None, per_file: Sequence[StageOverride | None]
) -> list[IngestRecipe]:
    """One recipe per file of an upload: the project's stored choice (read once), narrowed by the
    request's ``stages``, narrowed again by the file's own set. A file's set can only narrow the
    request's: a ``true`` for a stage the request's set has off is refused (422 ``processing_invalid``,
    ``stage_not_in_choice``). Files whose effective stages are equal get the same recipe object.

    Raises:
        RequestRejectedError: as :func:`project_recipe`; 422 ``too_many_stage_sets`` when the files
            name more than :data:`MAX_STAGE_SETS_PER_REQUEST` different effective sets.
    """
    stored = await _stored_choice()
    run = _narrowed(stored.choice, stages)
    by_stages: dict[frozenset[ProcessingStage], IngestRecipe] = {}
    recipes: list[IngestRecipe] = []
    for file_stages in per_file:
        choice = _narrowed(run, file_stages)
        if choice.stages not in by_stages:
            by_stages[choice.stages] = _recipe_of(stored, choice)
        recipes.append(by_stages[choice.stages])
    if any(stages & {'pose'} for stages in by_stages):
        await require_pose_model()
    if len(by_stages) > MAX_STAGE_SETS_PER_REQUEST:
        raise rejection(
            422,
            'too_many_stage_sets',
            TOO_MANY_STAGE_SETS.format(limit=MAX_STAGE_SETS_PER_REQUEST, sets=len(by_stages)),
        )
    return recipes
