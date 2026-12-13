"""The handle of a people seed (``_library_people_seed.seed_people``) as JSON, and back.

A recipe returns ``people_handle(people)``; the module's fixture reads ``people_from_handle(handle)``. The
foreign keys of the tables the seed loads are deferred while the recipe runs (``PEOPLE_TABLES``)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from _library_people_seed import PeopleSeed


PEOPLE_TABLES = (
    'photos', 'faces', 'face_state', 'entities', 'entity_state', 'entity_edges',
    'analysis_ledger', 'erasure_jobs', 'video_face_tracks', 'analysers',
)  # fmt: skip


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
