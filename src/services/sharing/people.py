"""Shared people: the names a recipient gives the persons of a library shared with them (chapter 15, lane L-SP).

"Anna" in my library and "Mum's Anna" in my mother's library are one person for sharing once I accepted the
link; no face moves and nobody is renamed. In a photo shared with me, Anna's face carries *my* name for her,
never my mother's.

:func:`linked_names` is what the share read path calls for a signed-in recipient. It reads in two transactions,
never one statement across libraries (the owner's rows in the owner's library, the names in the
recipient's), as the system actor: a share request is bound to the owner's library only, and the recipient's
library id is the guard's (:attr:`ShareScope.recipient_project_id`, the library of the signed-in person), never
a value a request sends.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from src.db.repos import library_people_reads as people_reads, person_faces, person_links as links
from src.db.repos.accounts import user_by_key
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.photo_reads import pictures_by_image_id
from src.db.repos.project_members import owner_key_of
from src.db.session import async_session_factory, project_tx, system_actor
from src.domain.embedding_spaces import Target
from src.domain.fold_face import chain_end
from src.domain.person_identity import AUTO_COSINE
from src.domain.share_words import (
    PEOPLE_FACE_SPACE_WORDS,
    PEOPLE_MATCH_LABEL,
    PEOPLE_NO_SHARE_WORDS,
)
from src.domain.wire_ids import parse_dashed, to_wire
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.sharing import PersonLink, PersonLinks
from src.services.accounts import audit
from src.services.curation.image_facts import shared_picture_url
from src.services.face_identity.graph import reference_hits
from src.services.face_identity.grouping import Decisions, face_vectors, read_decisions
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library.memories.eligibility import shared_eligibility
from src.services.library.people.listing import person_wire, require_person
from src.services.rejections import rejection
from src.services.sharing import credentials, guard


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.share_directory import AlbumShareRecord, PartnerRecord
    from src.services.accounts.audit import AuditContext
    from src.tasks.runtime.context import JobContext


async def _offered(
    session: AsyncSession,
    library: uuid.UUID,
    keys: Sequence[int],
    decisions: Decisions | None = None,
) -> dict[int, uuid.UUID]:
    """The persons among ``keys`` (by key, with their wire ids) that nobody kept out of sharing: no never-share
    mark, no exclusion rule naming them and, when ``decisions`` are given, no forget running."""
    shareable = await links.shareable_persons(session, library, keys)
    ruled = await person_faces.persons_named_by_rules(session, library)
    closed = decisions.closed if decisions is not None else set()
    return {k: i for k, i in shareable.items() if k not in ruled and k not in closed}


async def _linkable(
    session: AsyncSession, library: uuid.UUID, offered: Mapping[int, uuid.UUID]
) -> dict[int, list[uuid.UUID]]:
    """The ids a link to each of the ``offered`` persons may name: its own first, then those of the persons whose
    faces a regroup gave it, the nearest first, less the ones kept out of sharing."""
    earlier = await links.earlier_persons(session, library, list(offered))
    open_too = await _offered(session, library, [e.entity_key for e in earlier]) if earlier else {}
    out = {k: [i] for k, i in offered.items()}
    for e in earlier:
        if e.entity_key in open_too:
            out[e.person].append(e.entity_id)
    return out


async def linked_names(
    recipient_project_id: uuid.UUID,
    owner_project_id: uuid.UUID,
    person_entity_keys: Sequence[int],
) -> dict[int, str]:
    """The recipient's own names for the owner's persons ``person_entity_keys``, by the owner's key.

    A person answers a name only when the recipient accepted the link and the owner's person is neither
    marked never-share nor named by an exclusion rule of the owner's library; an unnamed person of the
    recipient answers none. A person with no answer is absent: the caller shows no name for them. A person
    that took over another's faces in a regroup of the owner's library answers to the link to that one, unless
    one names it itself.
    """
    keys = sorted(set(person_entity_keys))
    if not keys:
        return {}
    with system_actor('shared people: names of linked persons'):
        async with async_session_factory()() as session, project_tx(session, owner_project_id):
            offered = await _offered(session, owner_project_id, keys)
            linkable = await _linkable(session, owner_project_id, offered)
        if not offered:
            return {}
        async with async_session_factory()() as session, project_tx(session, recipient_project_id):
            names = await links.linked_person_names(
                session,
                recipient_project_id,
                owner_project_id,
                [i for ids in linkable.values() for i in ids],
            )
    found = {k: next((names[i] for i in ids if i in names), None) for k, ids in linkable.items()}
    return {k: name for k, name in found.items() if name is not None}


# --- the proposals job ---------------------------------------------------------------------------

SKIP_FACE_SPACE = 'face_space_differs'
"""The served reason of a library whose faces are not in the recipient's face space (its vectors cannot be compared)."""
JOB_PARAM = 'person_id'
KIND = 'share_people_match'


class FaceSpaceDiffersError(Exception):
    """A library's faces are in another face space than the recipient's, or in none: nothing to compare."""


@dataclass(frozen=True)
class _Side:
    """One library's reference vectors, one row per reference face, with the person (a key) each belongs to."""

    space: uuid.UUID
    persons: list[int]
    vectors: np.ndarray


async def _references(
    session: AsyncSession,
    project: uuid.UUID,
    persons: set[int],
    decisions: Decisions,
    *,
    face_space: uuid.UUID | None = None,
) -> _Side:
    """The reference faces of ``persons`` (merge chain ends) and their vectors in the library's primary face
    space: a face counts only while its person still owns it. With ``face_space``, a library whose primary face
    space is another one (compared by its model version id) raises :class:`FaceSpaceDiffersError`."""
    space = await get_primary_space(session, project, Target.FACE)
    if space is None or (face_space is not None and space.model_version_id != face_space):
        raise FaceSpaceDiffersError(project)
    pairs = [
        (proto.face_key, chain_end(proto.person_key, decisions.merged))
        for proto in await person_faces.prototypes(session, project)
        if proto.state in person_faces.OWNING and proto.state_person is not None
    ]
    wanted = [(f, p) for f, p in pairs if p in persons]
    vectors = await face_vectors(session, project, [f for f, _ in wanted])
    kept = [(f, p) for f, p in wanted if f in vectors]
    matrix = (
        np.stack([vectors[f] for f, _ in kept]) if kept else np.zeros((0, space.dim), np.float32)
    )
    return _Side(space.model_version_id, [p for _, p in kept], matrix)


async def _my_side(project: uuid.UUID, person_id: uuid.UUID) -> tuple[int, _Side] | None:
    """The recipient's person (by wire id) and its reference vectors; ``None`` for a person that is gone, is
    kept out of sharing, is named by a rule or is being forgotten."""
    async with async_session_factory()() as session, project_tx(session, project):
        person = (await people_reads.live_persons(session, project, [person_id]))[person_id]
        if person is None:
            return None
        key = person.entity_key
        decisions = await read_decisions(session, project)
        if key not in await _offered(session, project, [key], decisions):
            return None
        try:
            return key, await _references(session, project, {key}, decisions)
        except FaceSpaceDiffersError:
            return None


@dataclass(frozen=True)
class _Candidates:
    """The persons of another library that the recipient sees in a shared photo, and their reference faces."""

    side: _Side
    ids: dict[int, list[uuid.UUID]]
    """Each person's own id, then those of the persons it took over in a regroup."""


async def _their_side(
    library: uuid.UUID, reach: _Reach, face_space: uuid.UUID
) -> _Candidates | None:
    """The persons of ``library`` with a face in a photo the person is shown there that passes the share rule
    (``where_shared``, as the share's own page reads it): the whole library for a partner share, else the shared
    albums. Persons kept out of sharing are left out; the rest come with their reference vectors; ``None`` when
    there is no such person. Raises :class:`FaceSpaceDiffersError`."""
    async with async_session_factory()() as session:
        rule = await shared_eligibility(session, library)
    async with async_session_factory()() as session, project_tx(session, library):
        if reach.partner is not None:
            seen = await links.persons_in_library(session, library, rule.where_shared, rule.params)
        else:
            seen = await links.persons_in_albums(
                session,
                library,
                [a.album_entity_key for a in reach.albums],
                rule.where_shared,
                rule.params,
            )
        decisions = await read_decisions(session, library)
        offered = await _offered(session, library, sorted(seen), decisions)
        if not offered:
            return None
        side = await _references(session, library, set(offered), decisions, face_space=face_space)
        ids = {k: [i] for k, i in offered.items()}
        for e in await links.earlier_persons(session, library, list(offered)):
            ids[e.person].append(e.entity_id)
    return _Candidates(side, ids) if side.persons else None


def best_person(mine: _Side, theirs: _Side) -> tuple[int, float] | None:
    """The person of ``theirs`` whose reference face is closest to a reference face of ``mine``, at
    :data:`AUTO_COSINE` or more (the people service's own rule), with the cosine; ``None`` when none is."""
    hits = reference_hits(mine.vectors, theirs.vectors, AUTO_COSINE)
    best: dict[int, float] = {}
    for q in range(len(mine.persons)):
        for ref, sim in zip(*hits.of(q), strict=True):
            person = theirs.persons[int(ref)]
            best[person] = max(best.get(person, -1.0), float(sim))
    return max(best.items(), key=lambda kv: kv[1]) if best else None


SHARE_PAGE = 100
MAX_SHARE_PAGES = 20
"""The shares of a person are read a page at a time, at most this many pages (a bound, not a sort of the list)."""


@dataclass
class _Reach:
    """What of one library is shared with the person: album shares and, when the library is shared whole, the
    partner share (which covers every album)."""

    albums: list[AlbumShareRecord] = field(default_factory=list)
    partner: PartnerRecord | None = None


async def _shared_with(user_key: int, own_library: uuid.UUID) -> dict[uuid.UUID, _Reach]:
    """The shares of the person, by the library they are in: the album shares (S3, one keyset page at a time) and
    the partner shares that are live now (S14, at most ``MAX_PARTNER_LIBRARIES``)."""
    found: dict[uuid.UUID, _Reach] = {}
    after: int | None = None
    for _ in range(MAX_SHARE_PAGES):
        page = await credentials.shares_of_person(user_key, after=after, limit=SHARE_PAGE)
        for shared in page:
            if shared.share.project_id != own_library:
                found.setdefault(shared.share.project_id, _Reach()).albums.append(shared.share)
        if len(page) < SHARE_PAGE:
            break
        after = page[-1].share.share_key
    for record in await guard.live_partner_shares(user_key):
        if record.project_id != own_library:
            found.setdefault(record.project_id, _Reach()).partner = record
    return found


@dataclass
class MatchResult:
    proposed: int = 0
    libraries: int = 0
    skipped: dict[str, str] = field(default_factory=dict)
    """Why a library of a share was not compared, by the library's id: a served reason code."""


async def match_person(
    project: uuid.UUID,
    person_id: uuid.UUID,
    owner_user_key: int,
    *,
    cancelled: Callable[[], bool] = lambda: False,
) -> MatchResult:
    """Propose links from one person of ``project`` to persons of the libraries shared with the library's owner.

    One library at a time and no session open while vectors are compared. Rows are written in the recipient's
    library only, and only for a pair at :data:`AUTO_COSINE` or more; the best person of each library is the
    one proposal, and a person already proposed, accepted or refused is not proposed again.
    """
    result = MatchResult()
    with system_actor('shared people: proposals of one person'):
        mine = await _my_side(project, person_id)
        if mine is None:
            return result
        key, mine_side = mine
        for library, reach in (await _shared_with(owner_user_key, project)).items():
            if cancelled():
                break
            try:
                theirs = await _their_side(library, reach, mine_side.space)
            except FaceSpaceDiffersError:
                result.skipped[str(library)] = SKIP_FACE_SPACE
                continue
            result.libraries += 1
            found = None if theirs is None else best_person(mine_side, theirs.side)
            if theirs is not None and found is not None:
                result.proposed += await _propose(project, key, library, theirs.ids[found[0]])
    return result


async def _propose(
    project: uuid.UUID, person: int, library: uuid.UUID, other_ids: Sequence[uuid.UUID]
) -> int:
    """Write the proposal unless the person already has a link to that person (by any of ``other_ids``, the
    person's own id first) or an open one into that library."""
    async with async_session_factory()() as session, project_tx(session, project):
        known = await links.links_of_person(session, project, person)
        if any(
            k.other_project_id == library
            and (k.other_person_entity_id in other_ids or k.state == 'proposed')
            for k in known
        ):
            return 0
        await links.propose(session, project, person, library, other_ids[0])
    return 1


async def run_match_job(ctx: JobContext) -> dict[str, Any]:
    """``share_people_match``: propose links for the person ``params['person_id']`` of the bound library."""
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session, project_tx(session, project):
            owner = await owner_key_of(session, project)
        if owner is None:
            return {'proposed': 0, 'libraries': 0, 'skipped': {}}
        result = await match_person(
            project, uuid.UUID(str(ctx.params[JOB_PARAM])), owner, cancelled=ctx.cancelled
        )
    return {'proposed': result.proposed, 'libraries': result.libraries, 'skipped': result.skipped}


# --- a person's links: read, decide, never share ----------------------------------------------------------

DECISION_FROM: dict[str, tuple[str, ...]] = {
    'accepted': ('proposed', 'refused'),
    'refused': ('proposed', 'accepted'),
    'proposed': ('accepted', 'refused'),
}
"""The state each decision may start from: accept and refuse answer a proposal (and change an earlier answer);
the undo puts an answered link back to a proposal."""
AUDIT_OF = {
    'accepted': 'person_link_accepted',
    'proposed': 'person_link_removed',
    'refused': 'person_link_removed',
}


@dataclass(frozen=True)
class _Seen:
    """What the recipient may see of a library shared with them, about one of its persons."""

    owner_name: str
    kept_in: bool
    crop: tuple[str, uuid.UUID, str] | None
    """Where the share's pictures are (``albums/<share id>`` or ``partners/<partner id>``, under the share
    routes) and the photo of a picture of the person in them, or ``None``."""


async def _cache_key(session: AsyncSession, library: uuid.UUID, photo: uuid.UUID) -> str:
    """The cache key of a photo of ``library`` (what its picture url carries); the session is inside that
    library's ``project_tx``."""
    wire = to_wire(photo)
    return (await pictures_by_image_id(session, library, [wire]))[wire].cache_key


async def _seen(library: uuid.UUID, reach: _Reach, other_person: uuid.UUID) -> _Seen | None:
    """The owner's name, whether the person is still open to sharing and one shared photo that shows them; ``None``
    when the person is gone from that library."""
    by_album = {s.album_entity_key: s.share_id for s in reach.albums}
    async with async_session_factory()() as session:
        rule = await shared_eligibility(session, library)
    async with async_session_factory()() as session, project_tx(session, library):
        key = (await links.person_keys(session, library, [other_person])).get(other_person)
        if key is None:
            return None
        linked, key = key, await links.person_now(session, library, key)
        kept_in = len(await _offered(session, library, [linked, key])) == len({linked, key})
        crop = None
        if reach.partner is not None:
            image = await links.photo_of_person_in_library(
                session, library, key, rule.where_shared, rule.params
            )
            crop = (
                None
                if image is None
                else (
                    f'partners/{reach.partner.partner_id}',
                    image,
                    await _cache_key(session, library, image),
                )
            )
        elif by_album:
            photo = await links.photo_of_person(
                session, library, list(by_album), key, rule.where_shared, rule.params
            )
            crop = (
                None
                if photo is None
                else (
                    f'albums/{by_album[photo[0]]}',
                    photo[1],
                    await _cache_key(session, library, photo[1]),
                )
            )
        owner = await owner_key_of(session, library)
        user = None if owner is None else await user_by_key(session, owner)
    return _Seen(user.display_name if user else '', kept_in, crop)


async def _sentence(project: uuid.UUID, shared: dict[uuid.UUID, _Reach]) -> str | None:
    """Why there is nothing to propose: no library is shared with the person, or every one has another face space."""
    if not shared:
        return PEOPLE_NO_SHARE_WORDS
    async with async_session_factory()() as session, project_tx(session, project):
        mine = await get_primary_space(session, project, Target.FACE)
    for library in shared:
        async with async_session_factory()() as session, project_tx(session, library):
            theirs = await get_primary_space(session, library, Target.FACE)
        if (
            mine is not None
            and theirs is not None
            and theirs.model_version_id == mine.model_version_id
        ):
            return None
    return PEOPLE_FACE_SPACE_WORDS


async def person_links(project: uuid.UUID, person_id: str, api_prefix: str) -> PersonLinks:
    """``GET {L}/people/{person_id}/links``: the person's links, each with the recipient's own person, the owner of
    the other library and a picture of a photo the share shows (a proposal with no such picture is not shown)."""
    with system_actor('shared people: the links of a person'):
        async with async_session_factory()() as session, project_tx(session, project):
            person = await require_person(session, project, person_id)
            rows = await links.links_of_person(session, project, person.entity_key)
            owner = await owner_key_of(session, project)
        shared = {} if owner is None else await _shared_with(owner, project)
        shown: list[PersonLink] = []
        for row in rows:
            seen = await _seen(
                row.other_project_id,
                shared.get(row.other_project_id) or _Reach(),
                row.other_person_entity_id,
            )
            if seen is None or (row.state == 'proposed' and seen.crop is None):
                continue
            where, photo, key = seen.crop if seen.crop else (None, None, None)
            shown.append(
                PersonLink(
                    link_id=str(row.link_id),
                    state=row.state,
                    person_id=person_wire(person.person_id),
                    person_name=person.name,
                    owner_name=seen.owner_name,
                    crop_url=''
                    if where is None or photo is None or key is None
                    else shared_picture_url(
                        f'{api_prefix}/shared/{where}', to_wire(photo), 'thumbnail', key
                    ),
                    active=row.state == 'accepted' and seen.kept_in,
                    created_at=row.created_at.isoformat(),
                    decided_at=None if row.decided_at is None else row.decided_at.isoformat(),
                )
            )
        sentence = None if shown else await _sentence(project, shared)
    return PersonLinks(links=shown, sentence=sentence)


async def decide_link(
    project: uuid.UUID,
    person_id: str,
    link_id: str,
    to_state: str,
    context: AuditContext,
) -> None:
    """Move one of the person's links to ``to_state`` (``DECISION_FROM`` says from which states); a link already
    there stays, a link that is not the person's is 404. Accepting and undoing are written to the audit log in
    the same transaction. Nothing of any person or face changes."""
    async with async_session_factory()() as session, project_tx(session, project):
        person = await require_person(session, project, person_id)
        found = None
        wanted = parse_dashed(link_id)
        if wanted is None:
            wanted = None
        if wanted is not None:
            found = await links.link_of_person(session, project, person.entity_key, wanted)
        if found is None:
            raise rejection(404, 'not_found', f'no link {link_id!r} for this person')
        if found.state == to_state:
            return
        moved = await links.decide(
            session, project, person.entity_key, found.link_key, to_state, DECISION_FROM[to_state]
        )
        if moved:
            await audit.record_in(
                session,
                AUDIT_OF[to_state],
                'ok',
                context,
                subject_user_key=context.actor_user_key,
                project_id=project,
                detail={'person_id': person_wire(person.person_id), 'link_id': link_id},
            )


async def set_never_share(project: uuid.UUID, person_id: str, never_share: bool) -> None:
    """``PUT {L}/people/{person_id}/share_optout``: mark the person never-share (every link to them ends at once:
    a link is active only while the person has no mark) or take the mark off."""
    async with async_session_factory()() as session, project_tx(session, project):
        person = await require_person(session, project, person_id)
        await links.set_optout(session, project, person.entity_key, never_share=never_share)


async def start_find(session: AsyncSession, project: uuid.UUID, person_id: str) -> JobRefWire:
    """``POST {L}/people/{person_id}/links/find``: queue the proposals job for the person (409 ``job_busy`` while
    one runs for the library); ``session`` has no transaction open."""
    async with project_tx(session, project):
        person = await require_person(session, project, person_id)
    started = await start_job(
        session,
        KIND,
        project,
        params={JOB_PARAM: person_wire(person.person_id)},
        requested_by='api',
    )
    return JobRefWire(
        kind=KIND, kind_label=PEOPLE_MATCH_LABEL, id=str(started.job.id), label=PEOPLE_MATCH_LABEL
    )
