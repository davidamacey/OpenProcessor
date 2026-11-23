"""The people of a library: the list, one person's page, and the one way a route finds a person.

A person is an entity of kind ``person``. Its photo count is ``entity_state.member_count`` (ruling K4),
so the list pages on ``ix_entity_state_list`` and a person with no photo is left out of it (it stays
readable by id). A route resolves a ``person_id`` through :func:`require_person`: a person merged into
another answers as the live end of its chain, a deleted (forgotten) or unknown one is 404.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import library_people_reads as reads
from src.db.session import project_tx
from src.domain.list_totals import Total
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import People, PeopleQuery, Person, PersonCard
from src.services.curation.list_cursor import cursor_carry, decode_cursor_state, split_rows
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

STATE_NAMED, STATE_UNNAMED, STATE_HIDDEN = 'named', 'unnamed', 'hidden'


def person_wire(person_id: uuid.UUID) -> str:
    """A person is an entity: its wire id is the hyphenated uuid, as an album's and a keyword's (the
    content-derived ids of photos and faces are 32 hex digits)."""
    return str(person_id)


def face_thumbnail_url(face_id: uuid.UUID) -> str:
    """The route that serves a face's crop, under the bound project."""
    return f'{project_api_base()}/library/faces/{to_wire(face_id)}/thumbnail'


def _state(row: reads.PersonRow) -> str:
    if row.hidden:
        return STATE_HIDDEN
    return STATE_NAMED if row.name else STATE_UNNAMED


def card_of(row: reads.PersonRow) -> PersonCard:
    return PersonCard(
        person_id=person_wire(row.person_id),
        name=row.name,
        hidden=row.hidden,
        photo_count=row.photo_count,
        cover_url=None if row.cover_face_id is None else face_thumbnail_url(row.cover_face_id),
    )


async def read_person(session: AsyncSession, project: uuid.UUID, row: reads.PersonRow) -> Person:
    """The page of a person (the caller holds ``project_tx``): the card, its face counts and the
    revision a write is checked against."""
    counts = await reads.face_counts(session, project, row.entity_key)
    owned = sum(counts.get(state, 0) for state in reads.OWNING)
    return Person(
        **card_of(row).model_dump(),
        face_count=owned,
        suggested_count=counts.get('suggested', 0),
        state=_state(row),
        revision=row.revision,
    )


def person_uuid(person_id: str) -> uuid.UUID:
    """The uuid of a person's wire id; 404 for anything else."""
    try:
        return uuid.UUID(person_id)
    except ValueError:
        raise rejection(404, 'not_found', f'no person {person_id!r} in this library') from None


async def require_people(
    session: AsyncSession, project: uuid.UUID, person_ids: Sequence[str]
) -> list[reads.PersonRow]:
    """The live people the ids name, in order (the caller holds ``project_tx``): each the end of its
    merge chain, or 404 for an unknown, deleted or forgotten person. One set read for all of them."""
    wanted = [person_uuid(i) for i in person_ids]
    found = await reads.live_persons(session, project, wanted)
    for given, key in zip(person_ids, wanted, strict=True):
        if found[key] is None:
            raise rejection(404, 'not_found', f'no person {given!r} in this library')
    return [row for key in wanted if (row := found[key]) is not None]


async def require_person(
    session: AsyncSession, project: uuid.UUID, person_id: str
) -> reads.PersonRow:
    """The live person ``person_id`` names: see :func:`require_people`."""
    return (await require_people(session, project, [person_id]))[0]


async def person_detail(session: AsyncSession, project: uuid.UUID, person_id: str) -> Person:
    """One person's page."""
    async with project_tx(session, project):
        row = await require_person(session, project, person_id)
        return await read_person(session, project, row)


def _carried(cursor: str | None, sort_id: str) -> Total | None:
    carry = None if cursor is None else cursor_carry(cursor, sort_id=sort_id)
    if carry is None:
        return None
    return Total(int(carry['total']), bool(carry['total_capped']), bool(carry['total_unknown']))


async def list_people(session: AsyncSession, project: uuid.UUID, q: PeopleQuery) -> People:
    """One page of the people with a photo, in the order ``q.sort``; hidden people only with
    ``include_hidden``.

    Raises:
        CursorError: a cursor of another sort or garbage (400).
    """
    sort = reads.PEOPLE_SORTS[q.sort]
    after = None if q.cursor is None else decode_cursor_state(q.cursor, sort).after
    async with project_tx(session, project):
        total = _carried(q.cursor, sort.sort_id)
        if total is None:
            total = await reads.people_total(
                session, project, include_hidden=q.include_hidden, named=q.named
            )
        rows = await reads.people_page(
            session,
            project,
            sort,
            include_hidden=q.include_hidden,
            named=q.named,
            after=after,
            limit=q.limit + 1,
        )
    page, next_cursor = split_rows(rows, sort, q.limit, total.as_wire())
    return People(
        people=[card_of(reads.person_row(r)) for r in page],
        next_cursor=next_cursor,
        **total.as_wire(),
    )
