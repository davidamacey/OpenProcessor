"""A person's edits: name, hide, cover, merge, split, and a yes or a no on a face.

Each is one operation of the gallery's act path (kinds ``person_edit``, ``person_merge``,
``person_split``, ``face_confirm``; a move of faces to another person is a ``face_confirm`` with
``decision: moved``), written in one transaction and undone by withdrawing its claims
(``POST {L}/operations/{op_id}/undo``). A name, a hide and a merge are claims on the person's
entity; a merge folds the faces of the merged person to the end of the chain, so its undo gives them
back. A yes, a no and a split are claims on faces; a split is a ``face_rejected`` on the person and a
``face_confirmed`` on a new person.

Every act holds the project's people lock before any row lock (``GallerySubjects.people``), the order
the grouping and assignment jobs and the erasure of a person use, so a merge never races a grouping
chunk on the same person's faces. A person whose forget runs is refused (409 ``in_use``); a stale
``expected_revision`` is 409 ``revision_conflict``; a route resolves a merged-away id to the live
person first, as the reads do.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import library_people_reads as reads, person_faces
from src.db.repos.entities import create_entity, entity_id_for
from src.db.repos.person_details import read_birth_dates
from src.db.session import async_session_factory, project_tx
from src.domain import people_words as words
from src.domain.claim_builders_entity import (
    entity_cover_set,
    entity_created,
    entity_hidden,
    entity_merged,
    entity_named,
)
from src.domain.claim_builders_face import face_confirmed, face_rejected
from src.domain.claim_builders_library_advanced import person_birth_date_set, person_pinned_set
from src.domain.person_age import birthday_in
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import (
    FaceActRequest,
    FaceMoveRequest,
    PeopleMergeRequest,
    PeopleWriteResponse,
    Person,
    PersonPatch,
    SplitRequest,
    SplitResponse,
)
from src.services.library import settings
from src.services.library.graph.start import start_people_build
from src.services.library.people import face_choice, listing
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.schemas.curation.library_today import BirthDate

SPLIT_SLOT = 'split'
"""The slot of the person a split creates (``create_entity``): one new person per operation."""
REGRAPH_KINDS = frozenset({'person_merge', 'person_split', 'face_confirm'})
"""The acts that change which person a face belongs to, so the graph's people stages; a name, a hide, a cover or a
pin changes no relation (the graph reads names when it serves a fact), and a birth date feeds the holidays stage,
which the nightly full build runs."""
GRAPH_REQUESTER = 'library-people-edit'


def _people_subjects(
    entities: Sequence[int] = (), faces: Sequence[int] = ()
) -> human.GallerySubjects:
    return human.GallerySubjects(
        entity_keys=tuple(sorted(set(entities))), face_keys=tuple(sorted(set(faces))), people=True
    )


async def live_people(project: uuid.UUID, person_ids: Sequence[str]) -> list[reads.PersonRow]:
    """The live people the ids name (404 for a deleted one), refused with 409 ``in_use`` when a forget
    of one of them runs. A person's id may be a merged-away one: it names the person it was merged into."""
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await listing.require_people(session, project, person_ids)
        busy = await person_faces.persons_under_forget(session, project)
    for row in rows:
        if row.entity_key in busy:
            raise rejection(
                409,
                'in_use',
                f'person {listing.person_wire(row.person_id)} is being forgotten: no edits',
            )
    return rows


async def _page(project: uuid.UUID, person_id: uuid.UUID) -> Person:
    async with async_session_factory()() as session:
        return await listing.person_page(session, project, listing.person_wire(person_id))


async def _one(
    project: uuid.UUID,
    *,
    kind: str,
    params: dict[str, Any],
    subjects: human.GallerySubjects,
    build_for: human.GalleryBuilderFor,
    expected_revision: int | None = None,
) -> human.GalleryOneResult:
    try:
        done = await human.run_gallery_one(
            project,
            kind=kind,
            params=params,
            subjects=subjects,
            build_for=build_for,
            expected_revision=expected_revision,
        )
    except human.RevisionConflictError as exc:
        raise rejection(
            409, 'revision_conflict', f'the person changed since you saw it (revision {exc.actual})'
        ) from exc
    if done.status == 'missing':
        raise rejection(404, 'not_found', 'a person or face of this act is gone')
    if done.status == 'written' and kind in REGRAPH_KINDS:
        await start_people_build(project, str(done.op_id), requested_by=GRAPH_REQUESTER)
    return done


async def _cover(
    project: uuid.UUID, person: reads.PersonRow, face_id: str
) -> tuple[int, uuid.UUID]:
    """The photo of ``face_id`` when it is one of the person's faces: its key and wire id."""
    try:
        wanted = uuid.UUID(face_id)
    except ValueError:
        raise rejection(404, 'not_found', f'no face {face_id!r} in this library') from None
    async with async_session_factory()() as session, project_tx(session, project):
        found = await reads.owned_face_photo(session, project, person.entity_key, wanted)
    if found is None:
        raise rejection(
            422, 'validation_failed', f'face {face_id} is not one of the faces of this person'
        )
    return found


async def _birth_change(
    project: uuid.UUID, person: reads.PersonRow, name: str | None, patch: PersonPatch
) -> tuple[BirthDate | None, str] | None:
    """What the patch asks of the person's birth date: ``(date or None, 'set' | 'cleared')``, or ``None``
    when it asks nothing or the date is already so.

    Raises:
        RequestRejectedError: 422 for a person with no name or a date in the future.
    """
    if 'birth_date' not in patch.model_fields_set:
        return None
    asked = patch.birth_date
    if asked is not None and not (name or person.name):
        raise rejection(422, 'validation_failed', 'Name this person first.')
    async with async_session_factory()() as session, project_tx(session, project):
        today = settings.day_of(await settings.read_values(session, project))
        held = (await read_birth_dates(session, [person.entity_key])).get(person.entity_key)
    if (
        asked is not None
        and asked.year is not None
        and birthday_in(asked.year, asked.month, asked.day) > today
    ):
        raise rejection(422, 'validation_failed', 'A birth date is not in the future.')
    if (held is None and asked is None) or (
        held is not None
        and asked is not None
        and (held.month, held.day, held.year) == (asked.month, asked.day, asked.year)
    ):
        return None
    return asked, 'cleared' if asked is None else 'set'


def _pin_change(person: reads.PersonRow, patch: PersonPatch) -> bool | None:
    """What the patch asks of the person's pin: the new value, or ``None`` when it asks nothing or the
    person is already so. The limit is the write's to check (:func:`_pinning`)."""
    if patch.pinned is None or patch.pinned == person.pinned:
        return None
    return patch.pinned


def _pinning(
    project: uuid.UUID, drafts: Callable[[str], list[ClaimDraft]], *, pin: bool | None
) -> human.GalleryBuilderFor:
    """The builder of an edit that may pin a person: inside the write's own transaction a pin takes the
    project's pin lock, counts the pinned people and refuses past
    :data:`~src.db.repos.library_people_reads.PINNED_MAX` (the pinned block of the list is one bounded
    read, so a pin past it would be hidden); two pins at once cannot both pass the count.

    Raises:
        RequestRejectedError: 422 when it pins a person and the library already pins the most.
    """

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        if pin:
            await reads.lock_pins(session, project)
            held = await reads.pinned_people(session, project, include_hidden=True, named=None)
            if len(held) >= reads.PINNED_MAX:
                raise rejection(422, 'validation_failed', words.pin_limit(reads.PINNED_MAX))
        made = drafts(op_id)
        return lambda _seen: made

    return make


async def edit_person(project: uuid.UUID, person_id: str, patch: PersonPatch) -> Person:
    """Name, hide or unhide, pin or unpin, set the cover and the birth date of a person, in one operation checked against
    ``expected_revision``. A change that is already so writes nothing (no operation).

    Raises:
        RequestRejectedError: 404 unknown person, 409 ``revision_conflict`` or ``in_use``, 422 for a
            pin past the limit, a cover face that is not the person's, a birth date for a person with no name or in the future. The
            operation's params say ``birth_date: 'set'`` or ``'cleared'``, never the date.
    """
    (person,) = await live_people(project, [person_id])
    name = None if patch.name is None else ' '.join(patch.name.split())
    if patch.name is not None and not name:
        raise rejection(422, 'validation_failed', 'a name has a letter in it')
    cover = (
        None if patch.cover_face_id is None else await _cover(project, person, patch.cover_face_id)
    )
    birth = await _birth_change(project, person, name, patch)
    pin = _pin_change(person, patch)

    def drafts(op_id: str) -> list[ClaimDraft]:
        made: list[ClaimDraft] = []
        if name is not None and name != person.name:
            made.append(entity_named(person.entity_key, name=name, op_id=op_id))
        if patch.hidden is not None and patch.hidden != person.hidden:
            made.append(entity_hidden(person.entity_key, hidden=patch.hidden, op_id=op_id))
        if cover is not None:
            photo_key, image_id = cover
            made.append(
                entity_cover_set(
                    person.entity_key, photo_key=photo_key, photo_id=to_wire(image_id), op_id=op_id
                )
            )
        if birth is not None:
            date = birth[0]
            made.append(
                person_birth_date_set(
                    person.entity_key,
                    entity_kind='person',
                    month=None if date is None else date.month,
                    day=None if date is None else date.day,
                    year=None if date is None else date.year,
                    op_id=op_id,
                )
            )
        if pin is not None:
            made.append(
                person_pinned_set(person.entity_key, entity_kind='person', pinned=pin, op_id=op_id)
            )
        return made

    asked = {
        'name': name,
        'hidden': patch.hidden,
        'cover_face_id': patch.cover_face_id,
        'birth_date': None if birth is None else birth[1],
        'pinned': pin,
    }
    await _one(
        project,
        kind='person_edit',
        params={
            'person': listing.person_wire(person.person_id),
            **{k: v for k, v in asked.items() if v is not None},
        },
        subjects=_people_subjects([person.entity_key]),
        build_for=_pinning(project, drafts, pin=pin),
        expected_revision=patch.expected_revision,
    )
    return await _page(project, person.person_id)


async def merge_people(project: uuid.UUID, request: PeopleMergeRequest) -> Person:
    """Merge the people into ``into_person_id``: each gets a ``entity_merged`` claim and its faces
    fold to the target. Every person is checked against the revision the caller saw; a person already
    merged into the target is left as it is.

    Raises:
        RequestRejectedError: 404 unknown person, 409 ``revision_conflict`` or ``in_use``, 422 when
            one person is named with two different revisions.
    """
    named = [*request.person_ids, request.into_person_id]
    rows = await live_people(project, named)
    expected: dict[int, int] = {}
    for given, row in zip(named, rows, strict=True):
        asked = request.expected_revisions[given]
        if expected.setdefault(row.entity_key, asked) != asked:
            raise rejection(
                422, 'validation_failed', f'person {given} is named with two different revisions'
            )
    target = rows[-1]
    sources = {r.entity_key: r for r in rows[:-1] if r.entity_key != target.entity_key}

    def build_for(op_id: str) -> list[ClaimDraft]:
        return [
            entity_merged(key, into_entity_id=target.person_id, op_id=op_id)
            for key in sorted(sources)
        ]

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        drafts = build_for(op_id)

        def build(seen: human.GallerySeen) -> list[ClaimDraft]:
            for key, revision in sorted(expected.items()):
                human.require_revision(seen, entity_key=key, expected=revision)
            return drafts

        return build

    if sources:
        await _one(
            project,
            kind='person_merge',
            params={
                'into': listing.person_wire(target.person_id),
                'merged': [listing.person_wire(r.person_id) for _k, r in sorted(sources.items())],
            },
            subjects=_people_subjects(list(expected)),
            build_for=make,
        )
    return await _page(project, target.person_id)


def _decide(
    decide: Callable[..., ClaimDraft], person: reads.PersonRow, op_id: str, seen: human.GallerySeen
) -> list[ClaimDraft]:
    return [
        decide(
            seen.faces[key],
            person_key=person.entity_key,
            person_entity_id=person.person_id,
            op_id=op_id,
        )
        for key in sorted(seen.faces)
    ]


def _written(
    chosen: face_choice.Chosen, person: reads.PersonRow, *, confirm: bool
) -> tuple[list[int], int]:
    """The faces an act writes a claim for, and how many it leaves: a yes on a face the person
    already confirmed changes nothing, so it writes nothing (the claim log keeps no repeated yes)."""
    kept = [
        k
        for k in chosen.keys
        if not (confirm and chosen.owners.get(k) == (person.entity_key, 'confirmed'))
    ]
    return kept, len(chosen.keys) - len(kept)


async def decide_faces(
    project: uuid.UUID, person_id: str, request: FaceActRequest, *, confirm: bool
) -> PeopleWriteResponse:
    """A yes (``confirm``) or a no on each face for the person: ``face_confirmed`` puts the face in
    the person for good (a later grouping run keeps it), ``face_rejected`` keeps it out. The faces are
    ids or a whole list; a ``dry_run`` answers the counts and writes nothing.

    Raises:
        RequestRejectedError: 404 unknown person or face, 409 ``in_use`` or ``confirm_mismatch``, 422
            for a list over the bound.
    """
    (person,) = await live_people(project, [person_id])
    chosen = await face_choice.choose(project, person.entity_key, request)
    keys, skipped = _written(chosen, person, confirm=confirm)
    wire = listing.person_wire(person.person_id)
    answer = PeopleWriteResponse(
        n_faces=len(keys),
        n_photos=chosen.n_photos,
        n_skipped=skipped,
        dry_run=request.dry_run,
        person_id=wire,
        op_id=None,
    )
    if request.dry_run or not keys:
        return answer
    decide = face_confirmed if confirm else face_rejected

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        return lambda seen: _decide(decide, person, op_id, seen)

    done = await _one(
        project,
        kind='face_confirm',
        params={
            'person': wire,
            'decision': 'confirmed' if confirm else 'rejected',
            'n_faces': len(keys),
            'n_photos': chosen.n_photos,
            'by': 'list' if request.select else 'ids',
        },
        subjects=_people_subjects(faces=keys),
        build_for=make,
    )
    return answer.model_copy(update={'op_id': str(done.op_id)})


async def move_faces(
    project: uuid.UUID, person_id: str, request: FaceMoveRequest
) -> PeopleWriteResponse:
    """Move faces the person holds (assigned, confirmed or suggested to it) to another person: a
    ``face_rejected`` on the person, so no run puts them back, and a ``face_confirmed`` on the target.
    One operation; its undo gives every face back. A ``dry_run`` answers the counts and writes nothing.

    Raises:
        RequestRejectedError: 404 unknown person or face, 409 ``in_use`` or ``confirm_mismatch``, 422
            for the same person twice, a face the person does not hold or a list over the bound.
    """
    person, target = await live_people(project, [person_id, request.into_person_id])
    if person.entity_key == target.entity_key:
        raise rejection(422, 'validation_failed', 'choose another person to move the faces to')
    chosen = await face_choice.choose(project, person.entity_key, request)
    if any(chosen.owners.get(k, (None, ''))[0] != person.entity_key for k in chosen.keys):
        raise rejection(
            422,
            'validation_failed',
            'a move takes only faces the person holds or is suggested',
        )
    into = listing.person_wire(target.person_id)
    answer = PeopleWriteResponse(
        n_faces=len(chosen.keys),
        n_photos=chosen.n_photos,
        n_skipped=0,
        dry_run=request.dry_run,
        person_id=into,
        op_id=None,
    )
    if request.dry_run or not chosen.keys:
        return answer

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        def build(seen: human.GallerySeen) -> list[ClaimDraft]:
            out: list[ClaimDraft] = []
            for key in sorted(seen.faces):
                ref = seen.faces[key]
                out.append(
                    face_rejected(
                        ref,
                        person_key=person.entity_key,
                        person_entity_id=person.person_id,
                        op_id=op_id,
                    )
                )
                out.append(
                    face_confirmed(
                        ref,
                        person_key=target.entity_key,
                        person_entity_id=target.person_id,
                        op_id=op_id,
                    )
                )
            return out

        return build

    done = await _one(
        project,
        kind='face_confirm',
        params={
            'person': listing.person_wire(person.person_id),
            'into': into,
            'decision': 'moved',
            'n_faces': len(chosen.keys),
            'n_photos': chosen.n_photos,
            'by': 'list' if request.select else 'ids',
        },
        subjects=_people_subjects([person.entity_key, target.entity_key], chosen.keys),
        build_for=make,
    )
    return answer.model_copy(update={'op_id': str(done.op_id)})


async def split_person(project: uuid.UUID, person_id: str, request: SplitRequest) -> SplitResponse:
    """Move faces of the person to a new person: a ``face_rejected`` on the person (so no run puts
    them back) and a ``face_confirmed`` on the new one, which is named ``new_name`` when given.

    Raises:
        RequestRejectedError: 404 unknown person or face, 409 ``in_use``, 422 for a face that is not
            the person's.
    """
    (person,) = await live_people(project, [person_id])
    chosen = await face_choice.faces_of(project, request.face_ids)
    keys, n_photos, owners = chosen.keys, chosen.n_photos, chosen.owners
    strangers = [k for k in keys if owners.get(k, (None, ''))[0] != person.entity_key]
    if strangers or any(owners[k][1] not in person_faces.OWNING for k in keys):
        raise rejection(
            422,
            'validation_failed',
            'a split moves only faces the person holds (assigned or confirmed)',
        )
    name = None if request.new_name is None else ' '.join(request.new_name.split())

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        made = await create_entity(session, project, 'person', op_id=op_id, slot=SPLIT_SLOT)
        new_id = uuid.UUID(made.entity_id)

        def build(seen: human.GallerySeen) -> list[ClaimDraft]:
            named = [entity_named(made.entity_key, name=name, op_id=op_id)] if name else []
            out: list[ClaimDraft] = [
                entity_created(made.entity_key, kind='person', name=name, op_id=op_id),
                *named,
            ]
            for key in sorted(seen.faces):
                ref = seen.faces[key]
                out.append(
                    face_rejected(
                        ref,
                        person_key=person.entity_key,
                        person_entity_id=person.person_id,
                        op_id=op_id,
                    )
                )
                out.append(
                    face_confirmed(
                        ref, person_key=made.entity_key, person_entity_id=new_id, op_id=op_id
                    )
                )
            return out

        return build

    done = await _one(
        project,
        kind='person_split',
        params={
            'person': listing.person_wire(person.person_id),
            'new_name': name,
            'n_faces': len(keys),
            'n_photos': n_photos,
        },
        subjects=_people_subjects([person.entity_key], keys),
        build_for=make,
    )
    new_id = entity_id_for(str(done.op_id), SPLIT_SLOT)
    return SplitResponse(
        person=await _page(project, person.person_id), new_person=await _page(project, new_id)
    )
