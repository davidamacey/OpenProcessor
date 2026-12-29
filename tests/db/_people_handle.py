"""The handle of a people seed (``_library_people_seed.seed_people``) as JSON, and back.

A recipe returns ``people_handle(people)``; the module's fixture reads ``people_from_handle(handle)``. The
foreign keys of the tables the seed loads are deferred while the recipe runs (``PEOPLE_TABLES``).

:data:`PEOPLE_SEED` is the one seed of the people world: a module that adds rows of its own to it declares
``Seed(_extras, on=PEOPLE_SEED)`` with ``_extras(conn, handle)``; a module that adds none sets
``PG_SEED = PEOPLE_SEED``. The cache builds the world once and each module copies it."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from _app_plan import APP_ROLE
from _library_people_seed import PeopleSeed, seed_people
from fixtures.seed_cache import Seed


PEOPLE_TABLES = (
    'photos', 'faces', 'face_state', 'entities', 'entity_state', 'entity_edges',
    'analysis_ledger', 'erasure_jobs', 'video_face_tracks', 'analysers',
)  # fmt: skip


# Every face of a project: both indexes begin with the project and read the same rows, and the planner takes
# either at the same cost. A statement that orders by ``face_key`` names ``ix_faces_project_key`` alone.
PROJECT_FACES = 'ix_faces_project_key|uq_faces_face_id'


def people_handle(people: PeopleSeed, **extra: Any) -> dict[str, Any]:
    return {**asdict(people), 'project': str(people.project), **extra}


def people_from_handle(handle: Mapping[str, Any]) -> PeopleSeed:
    return PeopleSeed(
        project=uuid.UUID(handle['project']),
        photo_keys=list(handle['photo_keys']),
        face_keys=list(handle['face_keys']),
        person_keys=list(handle['person_keys']),
        analysers=dict(handle['analysers']),
        face_table=handle['face_table'],
    )


def people_recipe(conn: Any) -> dict[str, Any]:
    """The recipe body of :data:`PEOPLE_SEED`: the handle of :func:`people_handle`."""
    return people_handle(seed_people(conn, app_role=APP_ROLE))


PEOPLE_SEED = Seed(people_recipe, defer_foreign_keys=PEOPLE_TABLES)
