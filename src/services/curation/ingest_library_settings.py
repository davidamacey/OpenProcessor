"""The settings of a library that ride on an ingest recipe.

Kept apart from :mod:`~src.services.curation.ingest_service_factory`, which reaches the running app
(``src.main``): the ingest and dataset-import workers need only this, and must not pull the whole app,
and with it the vector role, into their import graph.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from src.config.project_context import current_project, current_project_id
from src.services.curation.ingest_library import is_library
from src.services.curation.ingest_recipe import curation_recipe
from src.services.library.encoder_choice import encoder_for
from src.services.library.people.face_switch import library_values


if TYPE_CHECKING:
    from src.services.curation.ingest_recipe import IngestRecipe


async def with_library_settings(recipe: IngestRecipe | None) -> IngestRecipe | None:
    """``recipe`` carrying the settings of the bound library (its face switch, and its encoder for a
    recipe this builds), read once in a short transaction of their own; a workspace's recipe, which
    has no library settings, is returned as it is. A given recipe keeps its encoders (``core``'s
    follows the install).

    Every path that builds a :class:`CurationIngestService` for a project (the request, the ingest worker,
    the dataset import) passes its recipe through here, so a library never ingests on the defaults."""
    if not is_library():
        return recipe
    values = await library_values(current_project_id())
    if recipe is None:
        recipe = curation_recipe(encoder_for(current_project().record, values))
    return dataclasses.replace(recipe, library_values=values)
