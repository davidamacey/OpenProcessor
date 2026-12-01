"""What waits for the person on the people screen: the numbers behind "25 faces to review".

Each count is the total of the list it opens, with the list's cap: the unnamed people are the people
list's total with ``named=false`` (the same where-clause, :func:`reads.people_total`); the faces in the
review band are the sum of the ``suggested_count`` of the listed people; the faces no person holds are
the number the grouping status serves. ``review_person_id`` is the first person of the list with
faces in the band, where the banner link opens. A count that did not finish inside its budget says so
(``*_unknown``) and is never read as zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_people_reads as reads
from src.db.session import project_tx
from src.schemas.curation.library_people import ReviewCounts
from src.services.library.exclusion_filters import people_filter
from src.services.library.people.listing import people_view, person_wire


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def review_counts(session: AsyncSession, project: uuid.UUID) -> ReviewCounts:
    """``GET {L}/people/review_counts``; ``session`` has no transaction open."""
    async with project_tx(session, project):
        left_out = people_view(await people_filter(session, project))
        unnamed = await reads.people_total(
            session, project, include_hidden=False, named=False, view=left_out
        )
        review = await reads.review_faces(session, project, left_out)
        person = await reads.review_person(session, project, left_out)
        unassigned = await reads.unassigned_faces(session, project)
    return ReviewCounts(
        unnamed_people=unnamed.n,
        unnamed_people_capped=unnamed.capped,
        unnamed_people_unknown=unnamed.unknown,
        review_faces=review.n,
        review_faces_capped=review.capped,
        review_faces_unknown=review.unknown,
        review_person_id=None if person is None else person_wire(person),
        unassigned_faces=unassigned.n,
        unassigned_faces_capped=unassigned.capped,
        unassigned_faces_unknown=unassigned.unknown,
    )
