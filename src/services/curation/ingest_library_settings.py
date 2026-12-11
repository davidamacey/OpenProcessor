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
from src.domain.processing_choice import ChoiceError, narrow
from src.services.curation import processing_store
from src.services.curation.ingest_recipe import curation_recipe
from src.services.library.encoder_choice import encoder_for
from src.services.library.settings import values_of


if TYPE_CHECKING:
    from src.schemas.curation.processing import StageOverride
    from src.services.curation.ingest_recipe import IngestRecipe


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
            (never repaired: a person writes a new one); 422 ``processing_invalid`` for an override
            that turns on a stage the choice has off.
    """
    record = current_project().record
    async with async_session_factory()() as session:
        try:
            stored = await processing_store.read(session, current_project_id(), record.kind)
        except processing_store.StoredChoiceInvalidError as exc:
            raise processing_store.refused(exc.error, 409) from exc
    choice = stored.choice
    if stages is not None:
        try:
            choice = narrow(choice, stages.stated(), faces_enabled=faces_enabled()).choice
        except ChoiceError as err:
            raise processing_store.refused(err) from err
    if record.kind != 'library':
        return curation_recipe(None, choice)
    values = values_of(stored.row.library if stored.row else {})
    return curation_recipe(encoder_for(record, values), choice, values)
