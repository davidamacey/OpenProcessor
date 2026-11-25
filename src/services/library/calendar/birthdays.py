"""The birthday link: a person says "this is X's birthday" about a calendar entry, once.

Only an entry typed ``birthday`` (Google's own type, or a yearly all-day entry of an ICS calendar) can be linked, and
the link covers the whole series: every occurrence of the entry takes the person. A person is addressed by the wire id
of the people list, turned once into the key at the live end of its merge chain (``person_end_keys``); a person who is
gone is refused, never linked. A person's link is a human decision: a calendar sync never rewrites it (the sync
writes columns that leave ``person_entity_key`` alone). ``person_id`` ``null`` clears the link.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import calendar_birthdays as repo, library_people_reads
from src.db.session import project_tx
from src.schemas.curation.library_calendar import BirthdayLink, BirthdayLinkRequest
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

BIRTHDAY = 'birthday'


def _not_found(calendar_event_id: str) -> Exception:
    return rejection(404, 'not_found', f'no calendar entry {calendar_event_id}')


async def link_person(
    session: AsyncSession, project: uuid.UUID, calendar_event_id: str, body: BirthdayLinkRequest
) -> BirthdayLink:
    """Link (or, with no ``person_id``, unlink) the entry's series and the person.

    Raises:
        RequestRejectedError: ``404 not_found`` for an unknown entry; ``422 validation_failed`` for an entry
            that is not a birthday or a person the library does not hold.
    """
    try:
        wanted = uuid.UUID(calendar_event_id)
    except ValueError as exc:
        raise _not_found(calendar_event_id) from exc
    async with project_tx(session, project):
        target = await repo.target_of(session, project, wanted)
        if target is None:
            raise _not_found(calendar_event_id)
        if target.event_type != BIRTHDAY:
            raise rejection(
                422, 'validation_failed', 'only a birthday entry can be linked to a person'
            )
        person_key: int | None = None
        if body.person_id is not None:
            try:
                person = uuid.UUID(body.person_id)
            except ValueError as exc:
                raise rejection(422, 'validation_failed', 'person_id is not a person id') from exc
            person_key = (
                await library_people_reads.person_end_keys(session, project, [person])
            ).get(person)
            if person_key is None:
                raise rejection(
                    422, 'validation_failed', f'no person {body.person_id} in this library'
                )
        n_entries = await repo.set_person(session, project, target, person_key)
    return BirthdayLink(
        calendar_event_id=calendar_event_id, person_id=body.person_id, n_entries=n_entries
    )
