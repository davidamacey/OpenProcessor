"""The people of a library: the list, one person's page, and the one way a route finds a person.

A person is an entity of kind ``person``. Its photo count is ``entity_state.member_count`` (ruling K4),
so the list pages on ``ix_entity_state_list`` and a person with no photo is left out of it (it stays
readable by id). While an exclusion rule hides photos, a person it names and a person with no photo
in view are left out of the list and its total (:func:`people_view`), and a photo count is the
grouped count over the photos the rules keep (:func:`viewed_rows`). A route resolves a ``person_id``
through :func:`require_person`: a person merged into another answers as the live end of its chain, a
deleted (forgotten) or unknown one is 404.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import library_people_reads as reads
from src.db.repos.core_people_reads import faces_by_ids
from src.db.repos.person_details import read_birth_dates
from src.db.session import project_tx
from src.domain.list_totals import Total
from src.domain.person_age import age_on
from src.domain.title_words import title_prefix_query
from src.domain.wire_ids import parse_dashed, to_wire
from src.schemas.curation.library_people import People, PeopleQuery, Person, PersonCard
from src.schemas.curation.library_today import BirthDate
from src.services.accounts import locked_access
from src.services.curation.image_facts import face_thumbnail_url
from src.services.curation.list_cursor import cursor_carry, decode_cursor_state, split_rows
from src.services.library import settings
from src.services.library.exclusion_filters import ViewFilter, keys_kept_by, people_filter
from src.services.library.people import relations
from src.services.privacy import cover_redaction as covers
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

STATE_NAMED, STATE_UNNAMED, STATE_HIDDEN = 'named', 'unnamed', 'hidden'


def person_wire(person_id: uuid.UUID) -> str:
    """A person is an entity: its wire id is the hyphenated uuid, as an album's and a keyword's (the
    content-derived ids of photos and faces are 32 hex digits)."""
    return str(person_id)


def _state(row: reads.PersonRow) -> str:
    if row.hidden:
        return STATE_HIDDEN
    return STATE_NAMED if row.name else STATE_UNNAMED


def card_of(row: reads.PersonRow, *, faces_covered: bool) -> PersonCard:
    """The card of a person. The cover is a crop of the person's face, the covered subject whole, so it is
    ``None`` while the in-app display action of faces is `blur` or `hide` (``faces_covered``)."""
    return PersonCard(
        person_id=person_wire(row.person_id),
        name=row.name,
        hidden=row.hidden,
        photo_count=row.photo_count,
        cover_url=(
            None
            if faces_covered or row.cover_face_id is None or row.cover_key is None
            else face_thumbnail_url(project_api_base(), to_wire(row.cover_face_id), row.cover_key)
        ),
        pinned=row.pinned,
    )


async def read_person(
    session: AsyncSession, project: uuid.UUID, row: reads.PersonRow, view: ViewFilter
) -> Person:
    """The page of a person (the caller holds ``project_tx``): the card, its face counts on the
    photos ``view`` keeps (so ``face_count`` is the faces list's total) and the revision a write is
    checked against."""
    counts = await reads.face_counts(session, project, row.entity_key, view.where, view.params)
    owned = sum(counts.get(state, 0) for state in reads.OWNING)
    (viewed,) = await viewed_rows(session, project, view, [row])
    covered = await covers.faces_covered(session, project)
    birth = (await read_birth_dates(session, [row.entity_key])).get(row.entity_key)
    often_with, groups = await relations.relations_of(session, project, row.entity_key)
    return Person(
        **card_of(viewed, faces_covered=covered).model_dump(),
        face_count=owned,
        suggested_count=counts.get('suggested', 0),
        state=_state(row),
        revision=row.revision,
        birth_date=None if birth is None else BirthDate(**dataclasses.asdict(birth)),
        age_years=None
        if birth is None
        else age_on(birth, settings.day_of(await settings.read_values(session, project))),
        often_with=often_with,
        groups=groups,
    )


def person_uuid(person_id: str) -> uuid.UUID:
    """The uuid of a person's wire id; 404 for anything else."""
    parsed = parse_dashed(person_id)
    if parsed is None:
        raise rejection(404, 'not_found', f'no person {person_id!r} in this library')
    return parsed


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


async def person_page(session: AsyncSession, project: uuid.UUID, person_id: str) -> Person:
    """One person's page whatever a rule says of it: the answer of a write to the person (the caller
    named it), never a read route."""
    async with project_tx(session, project):
        row = await require_person(session, project, person_id)
        return await read_person(session, project, row, await people_filter(session, project))


async def person_detail(session: AsyncSession, project: uuid.UUID, person_id: str) -> Person:
    """``GET {L}/people/{person_id}``: the page; 404 for a person a hide rule names, as the people
    list leaves it out, and for a person who is only in the locked folder while the folder is shut."""
    async with project_tx(session, project):
        row = await require_person(session, project, person_id)
        view = await people_filter(session, project)
        if row.entity_key in view.hidden_persons or (
            not locked_access.is_open()
            and await reads.only_in_locked_photos(session, row.entity_key)
        ):
            raise rejection(404, 'not_found', f'no person {person_id!r} in this library')
        return await read_person(session, project, row, view)


def _carried(cursor: str | None, sort_id: str) -> Total | None:
    carry = None if cursor is None else cursor_carry(cursor, sort_id=sort_id)
    if carry is None:
        return None
    return Total(int(carry['total']), bool(carry['total_capped']), bool(carry['total_unknown']))


async def list_people(session: AsyncSession, project: uuid.UUID, q: PeopleQuery) -> People:
    """One page of the people with a photo, in the order ``q.sort``; hidden people only with
    ``include_hidden``. The first page starts with the pinned people the filter keeps (at most
    :data:`~src.db.repos.library_people_reads.PINNED_MAX`, in the order they were pinned, whatever the
    sort); the pages never list a pinned person again, and the total counts every listed person once.

    Raises:
        CursorError: a cursor of another sort or garbage (400).
    """
    sort = reads.PEOPLE_SORTS[q.sort]
    title_q = title_prefix_query(q.q)
    after = None if q.cursor is None else decode_cursor_state(q.cursor, sort).after
    async with project_tx(session, project):
        view = await people_filter(session, project)
        left_out = people_view(view)
        total = _carried(q.cursor, sort.sort_id)
        if total is None:
            total = await reads.people_total(
                session,
                project,
                include_hidden=q.include_hidden,
                named=q.named,
                view=left_out,
                title_q=title_q,
            )
        pinned = await reads.pinned_people(
            session,
            project,
            include_hidden=q.include_hidden,
            named=q.named,
            view=left_out,
            title_q=title_q,
        )
        rows = await reads.people_page(
            session,
            project,
            sort,
            include_hidden=q.include_hidden,
            named=q.named,
            after=after,
            limit=q.limit + 1,
            view=_without(left_out, [r['entity_key'] for r in pinned]),
            title_q=title_q,
        )
        page, next_cursor = split_rows(rows, sort, q.limit, total.as_wire())
        shown = [] if q.cursor is not None else pinned
        cards = await viewed_rows(
            session, project, view, [reads.person_row(r) for r in [*shown, *page]]
        )
        covered = await covers.faces_covered(session, project)
    return People(
        people=[card_of(r, faces_covered=covered) for r in cards],
        next_cursor=next_cursor,
        **total.as_wire(),
    )


def _without(view: reads.PeopleView, keys: Sequence[int]) -> reads.PeopleView:
    """``view`` that also leaves out ``keys``: the people the pinned block already shows."""
    return dataclasses.replace(view, exclude_keys=[*view.exclude_keys, *keys])


def people_view(view: ViewFilter) -> reads.PeopleView:
    """What the people list leaves out under ``view``: the persons a hide rule names, and a person
    with no photo in view (shown with none, it would tell that the hidden photos exist)."""
    return reads.PeopleView(sorted(view.hidden_persons), view.where, view.params)


async def viewed_rows(
    session: AsyncSession, project: uuid.UUID, view: ViewFilter, rows: list[reads.PersonRow]
) -> list[reads.PersonRow]:
    """The rows as a hide rule lets the person see them: each photo count is the grouped count over
    the photos the rules keep (never ``member_count``), and a cover face on a photo a rule hides is
    not served. The rows unchanged while no hide rule is enabled. Three set reads for the page."""
    if not view.applies or not rows:
        return rows
    counts = await reads.visible_photo_counts(
        session, [r.entity_key for r in rows], view.where, view.params
    )
    boxes = await faces_by_ids(
        session, project, [r.cover_face_id for r in rows if r.cover_face_id is not None]
    )
    kept = set(await keys_kept_by(session, view, [b.photo_key for b in boxes.values()]))
    shown = {face for face, b in boxes.items() if b.photo_key in kept}
    return [
        dataclasses.replace(
            r,
            photo_count=counts.get(r.entity_key, 0),
            cover_face_id=r.cover_face_id if r.cover_face_id in shown else None,
        )
        for r in rows
    ]
