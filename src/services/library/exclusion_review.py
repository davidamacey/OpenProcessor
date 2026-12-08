"""The review of an exclusion rule: the photos its sweep found, and a person's yes or no on them.

``GET {L}/exclusions/{rule_id}/candidates`` lists the photos waiting for a decision, best candidate
first, each with the evidence that made it a candidate. ``POST .../candidates/decide`` is one library
operation (kind ``exclusion_decide``, undone by withdrawing its claims): ``forced`` keeps the photos
under the rule (an ``exclusion_forced`` claim on each photo, and a ``face_confirmed`` claim for each
candidate face, which joins the person's reference faces), ``released`` takes them out of it (an
``exclusion_released`` claim, and a ``face_rejected`` claim so no sweep proposes the face again).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.config.project_context import project_api_base
from src.db.queries.library_filter.exclusions import ENTITY_ID_SQL
from src.db.repos import exclusion_review as review
from src.db.repos.photo_reads import pin_pictures
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_face import face_confirmed, face_rejected
from src.domain.claim_builders_library_advanced import exclusion_forced, exclusion_released
from src.domain.fold_face import chain_end
from src.domain.library_operations import EXCLUSION_DECIDE
from src.domain.list_totals import Total
from src.domain.wire_ids import WireIdError, parse_dashed
from src.schemas.curation.library_curate import (
    CandidateEvidence,
    ExclusionCandidatePhoto,
    ExclusionCandidates,
)
from src.schemas.curation.library_organise import LibraryOpResponse
from src.services.curation.image_facts import face_thumbnail_url
from src.services.curation.list_cursor import cursor_carry, decode_cursor_state, split_rows
from src.services.face_identity.grouping import read_decisions
from src.services.library import query
from src.services.library.exclusions import RuleNotFoundError
from src.services.library.tiles import tiles_for
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.schemas.curation.library_curate import ExclusionDecisionRequest
    from src.schemas.curation.library_organise import PageQuery


def _rule_uuid(rule_id: str) -> uuid.UUID:
    parsed = parse_dashed(rule_id)
    if parsed is None:
        raise RuleNotFoundError(rule_id)
    return parsed


async def _rule(session: AsyncSession, project: uuid.UUID, rule_id: uuid.UUID) -> review.RuleRef:
    found = await review.rule_ref(session, project, rule_id)
    if found is None:
        raise RuleNotFoundError(str(rule_id))
    return found


async def list_candidates(
    session: AsyncSession, project: uuid.UUID, rule_id: str, q: PageQuery
) -> ExclusionCandidates:
    """One page of the photos waiting for a decision under the rule, highest score first.

    Raises:
        RuleNotFoundError: no such rule (404).
        CursorError: a cursor of another list (400)."""
    sort = review.CANDIDATE_SORT
    wanted = _rule_uuid(rule_id)
    after = None if q.cursor is None else decode_cursor_state(q.cursor, sort).after
    async with project_tx(session, project):
        ref = await _rule(session, project, wanted)
        carry = None if q.cursor is None else cursor_carry(q.cursor, sort_id=sort.sort_id)
        total = (
            Total(int(carry['total']), bool(carry['total_capped']), bool(carry['total_unknown']))
            if carry is not None
            else await review.waiting_total(session, project, ref.rule_key)
        )
        rows = await review.waiting_page(
            session, project, ref.rule_key, after=after, limit=q.limit + 1
        )
        page, next_cursor = split_rows(rows, sort, q.limit, total.as_wire())
        keys = [int(r['photo_key']) for r in page]
        evidence = await review.rows_of_photos(session, ref.rule_key, keys)
        tiles = await tiles_for(session, await query.library_scope(session, project), keys)
        pictures = await pin_pictures(session, keys)
    by_photo: dict[int, list[CandidateEvidence]] = {}
    for row in evidence:
        by_photo.setdefault(row.photo_key, []).append(
            CandidateEvidence(
                kind=row.evidence,
                score=row.score,
                face_id=row.face_id,
                face_url=None
                if row.face_id is None
                else face_thumbnail_url(
                    project_api_base(), row.face_id, pictures[row.photo_key].cache_key
                ),
            )
        )
    served = dict(zip(keys, tiles, strict=False))
    return ExclusionCandidates(
        photos=[
            ExclusionCandidatePhoto(**served[k].model_dump(), evidence=by_photo.get(k, []))
            for k in keys
            if k in served
        ],
        next_cursor=next_cursor,
        **total.as_wire(),
    )


async def _person_of(
    session: AsyncSession, project: uuid.UUID, ref: review.RuleRef
) -> tuple[int, uuid.UUID] | None:
    """The live person a person rule names: its key at the end of the merge chain and its wire id."""
    if ref.subject_kind != 'person':
        return None
    rule = await review.person_rule(session, project, ref.rule_id)
    if rule is None:
        return None
    key = chain_end(rule.person_key, (await read_decisions(session, project)).merged)
    wire = (await session.execute(text(ENTITY_ID_SQL), {'project': project, 'key': key})).scalar()
    return None if wire is None else (key, wire)


def _drafts(
    decision: str,
    rule_id: uuid.UUID,
    keys: list[int],
    faces: set[int],
    person: tuple[int, uuid.UUID] | None,
    op_id: str,
    seen: human.GallerySeen,
) -> list[ClaimDraft]:
    photo_claim = exclusion_forced if decision == 'forced' else exclusion_released
    drafts = [photo_claim(k, rule_id=rule_id, op_id=op_id) for k in keys if k in seen.photos]
    if person is not None:
        face_claim = face_confirmed if decision == 'forced' else face_rejected
        drafts += [
            face_claim(seen.faces[f], person_key=person[0], person_entity_id=person[1], op_id=op_id)
            for f in sorted(faces)
            if f in seen.faces
        ]
    return drafts


async def decide(
    project: uuid.UUID, rule_id: str, body: ExclusionDecisionRequest
) -> LibraryOpResponse:
    """Keep the photos under the rule (``forced``) or release them (``released``), as one operation
    the library's undo takes back; a candidate face is confirmed or rejected for the rule's person with
    it. A photo id the library does not hold is left out.

    Raises:
        RuleNotFoundError: no such rule (404).
        RequestRejectedError: 404 when no photo of the request is in the library, or one is gone while
            the act writes; 422 for an id that is not a photo id."""
    wanted = _rule_uuid(rule_id)
    async with async_session_factory()() as session, project_tx(session, project):
        ref = await _rule(session, project, wanted)
        try:
            found = await photo_keys_by_image_id(session, project, body.image_ids)
        except WireIdError as exc:
            raise rejection(422, 'validation_failed', str(exc)) from exc
        keys = sorted(found.values())
        rows = await review.rows_of_photos(session, ref.rule_key, keys)
        person = await _person_of(session, project, ref)
    if not keys:
        raise rejection(404, 'not_found', 'none of these photos is in this library')
    faces = {r.face_key for r in rows if r.face_key is not None} if person is not None else set()

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        return lambda seen: _drafts(body.decision, ref.rule_id, keys, faces, person, op_id, seen)

    params: dict[str, Any] = {
        'rule': str(ref.rule_id),
        'decision': body.decision,
        'n_photos': len(keys),
        'n_faces': len(faces),
    }
    done = await human.run_gallery_one(
        project,
        kind=EXCLUSION_DECIDE,
        params=params,
        subjects=human.GallerySubjects(
            photo_keys=tuple(keys), face_keys=tuple(sorted(faces)), people=bool(faces)
        ),
        build_for=make,
    )
    if done.status == 'missing':
        raise rejection(404, 'not_found', 'a photo or face of this decision is gone')
    return LibraryOpResponse(
        dry_run=False,
        n_photos=len(keys) if done.status == 'written' else 0,
        changes={body.decision: len(keys)} if done.status == 'written' else {},
        op_id=None if done.op_id is None else str(done.op_id),
        job_id=None,
    )


__all__ = ['decide', 'list_candidates']
