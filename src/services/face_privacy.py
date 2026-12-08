"""What face data a deployment still stores (#379), counted in PostgreSQL.

Face rows, person entities and person names are personal data. Nothing here returns an id, a name or
a vector: only counts. The removal of all of it is the erasure runner's ``faces_all`` subject
(:mod:`src.services.erasure.purges`), started by ``scripts/purge_face_data.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.db.repos import erasure_purges
from src.db.session import async_session_factory, deployment_tx


@dataclass(frozen=True)
class FaceDataCounts:
    faces: int
    persons: int
    named_persons: int

    def is_empty(self) -> bool:
        return not (self.faces or self.persons or self.named_persons)


def stored_summary(counts: FaceDataCounts) -> str:
    """One sentence for the health report and the startup log; counts only."""
    return (
        f'faces are off but face data is stored ({counts.faces} faces, {counts.persons} persons, '
        f'{counts.named_persons} named); the face routes refuse it; '
        'remove it with ./openprocessor faces purge --yes'
    )


async def stored_face_counts() -> FaceDataCounts:
    """The faces, persons and named persons of every project (one statement)."""
    async with (
        async_session_factory()() as session,
        deployment_tx(
            session, 'count the stored face data of every project for the faces-off report'
        ),
    ):
        return FaceDataCounts(*await erasure_purges.face_counts(session))
