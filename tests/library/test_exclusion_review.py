"""The review of an exclusion rule: the claims a yes or a no writes, and (pending the wave run, against
PostgreSQL 18) the candidate list, the decision, its undo and the isolation of another library's rule.

Offline: a ``forced`` decision is an ``exclusion_forced`` claim on each photo and a ``face_confirmed``
claim on each candidate face; a ``released`` one an ``exclusion_released`` claim and a
``face_rejected`` claim; a rule that names no person writes no face claim. The database cases read the
photo's state and the person's reference faces after the decision.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.claim_kinds import ClaimKind
from src.domain.fold_gallery_state import FaceRef
from src.schemas.curation.library_curate import ExclusionDecisionRequest
from src.services.library import exclusion_review as review
from src.services.record import human


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld

RULE = uuid.UUID(int=7)
PERSON = (900, uuid.UUID(int=8))
OP = 'op-1'


def _seen(photos: tuple[int, ...], faces: dict[int, int]) -> human.GallerySeen:
    return human.GallerySeen(
        photos=dict.fromkeys(photos, 0),
        entities={},
        faces={f: FaceRef(f'{f:032x}', p) for f, p in faces.items()},
        missing=human.GallerySubjects(),
    )


def _kinds(decision: str, person: tuple[int, uuid.UUID] | None) -> list[ClaimKind]:
    drafts = review._drafts(
        decision, RULE, [1, 2], {10, 20}, person, OP, _seen((1, 2), {10: 1, 20: 2})
    )
    return [d.kind for d in drafts]


def test_forcing_keeps_the_photos_and_confirms_the_candidate_faces() -> None:
    assert _kinds('forced', PERSON) == [
        ClaimKind.EXCLUSION_FORCED,
        ClaimKind.EXCLUSION_FORCED,
        ClaimKind.FACE_CONFIRMED,
        ClaimKind.FACE_CONFIRMED,
    ]


def test_releasing_frees_the_photos_and_rejects_the_candidate_faces() -> None:
    assert _kinds('released', PERSON) == [
        ClaimKind.EXCLUSION_RELEASED,
        ClaimKind.EXCLUSION_RELEASED,
        ClaimKind.FACE_REJECTED,
        ClaimKind.FACE_REJECTED,
    ]


def test_a_rule_that_names_no_person_writes_no_face_claim() -> None:
    assert _kinds('forced', None) == [ClaimKind.EXCLUSION_FORCED, ClaimKind.EXCLUSION_FORCED]


def test_a_photo_or_face_that_is_gone_is_left_out_of_the_claims() -> None:
    drafts = review._drafts('forced', RULE, [1, 2], {10, 20}, PERSON, OP, _seen((1,), {10: 1}))
    assert [d.kind for d in drafts] == [ClaimKind.EXCLUSION_FORCED, ClaimKind.FACE_CONFIRMED]


def test_the_claims_name_the_rule_and_the_person_by_wire_id() -> None:
    drafts = review._drafts('forced', RULE, [1], {10}, PERSON, OP, _seen((1,), {10: 1}))
    photo, face = drafts
    assert photo.payload.model_dump(mode='json') == {'rule_id': str(RULE)}
    assert face.payload.model_dump(mode='json') == {'person_entity_id': str(PERSON[1])}
    assert face.subject.entity_key == PERSON[0]


def test_a_rule_id_that_is_not_an_id_is_not_found() -> None:
    from src.services.library.exclusions import RuleNotFoundError

    body = ExclusionDecisionRequest(image_ids=['a' * 32], decision='forced')
    with pytest.raises(RuleNotFoundError):
        asyncio.run(review.decide(uuid.UUID(int=1), 'nope', body))


def test_a_decision_asks_for_at_least_one_photo() -> None:
    with pytest.raises(ValueError, match='at least 1'):
        ExclusionDecisionRequest(image_ids=[], decision='forced')


# --- against PostgreSQL (pending the wave run) --------------------------------------------------------


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    from db._library_people_seed import new_people_world

    return new_people_world(pg)


def _world(w: PeopleWorld) -> dict[str, Any]:
    """A person with one confirmed face, and a candidate face on another photo (a person's own face
    is not a candidate): the rule, the candidate's photo, face and wire ids."""
    from db._library_people_seed import look, put_faces

    from src.schemas.curation.library_curate import ExclusionRuleCreate, PersonSubject
    from src.services.library import exclusions

    (own, candidate) = put_faces(w, [(look(0), 1), (look(1), 2)])
    person = w.person()
    w.assign(own, person, state='confirmed')
    (wire,) = w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0]
    request = ExclusionRuleCreate(
        subject_kind='person', subject=PersonSubject(person_id=str(wire)), level='hide'
    )
    rule = w.run(lambda s: exclusions.create_rule(s, w.project, request)).rule.rule_id
    photo = w.photo(2)
    w.sql(
        'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, face_key, evidence, score) '
        'SELECT %s, rule_key, %s, %s, %s, 0.41 FROM exclusion_rules WHERE rule_id = %s',
        w.project, photo, candidate, 'face', rule,
    )  # fmt: skip
    (image_id,) = w.sql(
        "SELECT encode(uuid_send(image_id), 'hex') FROM photos WHERE photo_key = %s", photo
    )[0]
    return {
        'person': person, 'rule': rule, 'photo': photo, 'face': candidate, 'image': str(image_id),
    }  # fmt: skip


def _decide(w: PeopleWorld, world: dict[str, Any], decision: str) -> Any:
    body = ExclusionDecisionRequest(image_ids=[world['image']], decision=decision)

    async def go() -> Any:
        with w.bound():
            return await review.decide(w.project, world['rule'], body)

    return asyncio.run(go())


def _listed(w: PeopleWorld, world: dict[str, Any]) -> Any:
    from src.schemas.curation.library_organise import PageQuery

    return w.run(
        lambda s: review.list_candidates(
            s, w.project, world['rule'], PageQuery(cursor=None, limit=50)
        )
    )


@pytest.mark.db
def test_the_candidate_list_serves_the_photo_with_its_evidence(w: PeopleWorld) -> None:
    world = _world(w)
    page = _listed(w, world)
    assert [p.image_id for p in page.photos] == [world['image']]
    assert [(e.kind, round(e.score, 2)) for e in page.photos[0].evidence] == [('face', 0.41)]
    assert (page.total, page.next_cursor) == (1, None)


@pytest.mark.db
def test_forcing_confirms_the_face_and_keeps_the_photo_under_the_rule(w: PeopleWorld) -> None:
    world = _world(w)
    done = _decide(w, world, 'forced')
    assert (done.n_photos, done.changes) == (1, {'forced': 1})
    assert w.state(world['face']) == (world['person'], 'confirmed')
    assert w.sql('SELECT decision FROM photo_exclusions WHERE photo_key = %s', world['photo']) == [
        ('forced',)
    ]
    assert _listed(w, world).photos == []


@pytest.mark.db
def test_releasing_rejects_the_face_and_returns_the_photo(w: PeopleWorld) -> None:
    world = _world(w)
    _decide(w, world, 'released')
    assert w.state(world['face'])[1] != 'confirmed'
    assert w.sql('SELECT decision FROM photo_exclusions WHERE photo_key = %s', world['photo']) == [
        ('released',)
    ]
    assert _listed(w, world).photos == []


@pytest.mark.db
def test_the_undo_of_a_decision_brings_the_candidate_back(w: PeopleWorld) -> None:
    from src.services.record.human import undo_gallery_operation

    world = _world(w)
    done = _decide(w, world, 'forced')

    async def undo() -> Any:
        with w.bound():
            return await undo_gallery_operation(w.project, uuid.UUID(done.op_id))

    asyncio.run(undo())
    assert w.sql('SELECT 1 FROM photo_exclusions WHERE photo_key = %s', world['photo']) == []
    assert w.state(world['face'])[1] != 'confirmed'
    assert len(_listed(w, world).photos) == 1


@pytest.mark.db
def test_another_librarys_rule_is_not_found(
    w: PeopleWorld, pg: Any, bound_async_engine: Any
) -> None:
    from db._library_people_seed import new_people_world

    from src.schemas.curation.library_organise import PageQuery
    from src.services.library.exclusions import RuleNotFoundError

    world = _world(w)
    other = new_people_world(pg)

    async def go() -> None:
        with other.bound():
            body = ExclusionDecisionRequest(image_ids=[world['image']], decision='forced')
            with pytest.raises(RuleNotFoundError):
                await review.decide(other.project, world['rule'], body)

    asyncio.run(go())
    with pytest.raises(RuleNotFoundError):
        other.run(
            lambda s: review.list_candidates(
                s, other.project, world['rule'], PageQuery(cursor=None, limit=5)
            )
        )
