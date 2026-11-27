"""A new face of an excluded person, as the assignment stores it.

Offline: the call scores each new face the assignment did not place in the person against the person's
reference faces and hands the faces at or above the context band's floor to the candidate writer; a
library with no person rule, or a face model with no fitted thresholds, writes nothing. Against
PostgreSQL 18 (pending the wave run): a new face in the context band with the person close by in time
is a candidate before its photo's ledger row says it is processed, so the photo is in no list; a face
the assignment placed in the question band is covered by the person predicate and needs no row.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.db.repos import exclusion_review as review_repo, exclusion_sweep as sweep_repo
from src.db.repos.person_faces import FaceRow
from src.domain.exclusion_person_score import person_centre
from src.domain.exclusion_thresholds import FITTED, Thresholds
from src.services.face_identity.grouping import Decisions
from src.services.library import exclusion_sweep as sweep


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld

PROJECT = uuid.UUID(int=9)
RULE = review_repo.PersonRule(rule_key=1, rule_id=uuid.UUID(int=10), person_key=50)
FITTED_MODEL = Thresholds(t_exclude=0.30, context_margin=0.04, t_strict=0.40)
NO_SESSION: Any = None
"""The calls are replaced below, so the session is never touched."""
NO_DECISIONS = Decisions(merged={}, anchored_persons=set(), closed=set())


def _unit(*values: float) -> np.ndarray:
    v = np.array(values, np.float32)
    return v / np.linalg.norm(v)


class _Spy:
    """Stands in for the database calls the call makes, and records what it wrote."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, rules: list[Any], model: str) -> None:
        self.scored: list[dict[int, float]] = []
        self.written: list[Any] = []

        async def person_rules(*_a: Any) -> list[Any]:
            return rules

        async def space(_target: Any) -> Any:
            return SimpleNamespace(model_key=model)

        async def candidates_of(
            _s: Any, _p: Any, _person: int, _d: Any, scores: dict[int, float], _t: Any
        ) -> list[Any]:
            self.scored.append(dict(scores))
            return [
                SimpleNamespace(photo_key=k, face_key=k, evidence='context', score=s)
                for k, s in scores.items()
            ]

        async def lock_rule(*_a: Any) -> bool:
            return True

        async def write(_s: Any, _p: Any, rule_key: int, person: int, rows: Any) -> int:
            self.written.append((rule_key, person, rows))
            return len(rows)

        monkeypatch.setattr(review_repo, 'person_rules', person_rules)
        monkeypatch.setattr(sweep, 'embedding_space', space)
        monkeypatch.setattr(sweep, 'candidates_of', candidates_of)
        monkeypatch.setattr(sweep_repo, 'lock_rule', lock_rule)
        monkeypatch.setattr(sweep_repo, 'write_candidates', write)


def _call(spy_faces: list[FaceRow], vectors: dict[int, np.ndarray], covered: dict[int, int]) -> int:
    references = ([50, 50], {0: _unit(1, 0, 0), 1: _unit(1, 0.1, 0)})
    return asyncio.run(
        sweep.inherit_candidates(
            NO_SESSION, PROJECT, spy_faces, vectors, references, NO_DECISIONS, covered
        )
    )


def _faces(*keys: int) -> list[FaceRow]:
    return [FaceRow(k, f'{k:032x}', 100 + k, 0.9, 80) for k in keys]


def test_a_face_the_assignment_left_out_is_scored_against_the_persons_reference_faces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(FITTED, 'a_fitted_model', FITTED_MODEL)
    spy = _Spy(monkeypatch, [RULE], 'a_fitted_model')
    vectors = {
        1: _unit(
            0.28, 0.96, 0
        ),  # about 0.33 to the centre of the references: above the band's floor
        2: _unit(0.05, 1, 0),  # far below the band
        3: _unit(1, 0, 0),  # placed in the person by the assignment: covered already
    }
    assert _call(_faces(1, 2, 3), vectors, {3: 50}) == 1
    assert len(spy.scored) == 1
    assert set(spy.scored[0]) == {1}
    centre = person_centre(np.stack([_unit(1, 0, 0), _unit(1, 0.1, 0)]))
    assert spy.scored[0][1] == pytest.approx(float(vectors[1] @ centre))
    assert [(rule, person) for rule, person, _ in spy.written] == [(1, 50)]


def test_a_face_that_matches_only_an_outlier_reference_is_no_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(FITTED, 'a_fitted_model', FITTED_MODEL)
    spy = _Spy(monkeypatch, [RULE], 'a_fitted_model')
    refs = {i: _unit(1, 0, 0) for i in range(29)} | {29: _unit(0, 1, 0)}
    face = _unit(0, 0.35, np.sqrt(1 - 0.35**2))  # 0.35 to the outlier: a best match above t_exclude
    assert FITTED_MODEL.t_exclude <= 0.35
    written = asyncio.run(
        sweep.inherit_candidates(
            NO_SESSION, PROJECT, _faces(1), {1: face}, ([50] * 30, refs), NO_DECISIONS, {}
        )
    )
    assert written == 0
    assert spy.written == []


def test_a_new_face_follows_the_sweeps_rule_for_faces_that_fail_the_quality_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both callers end in ``candidates_of``: a blurred face at 0.33 is no candidate, a clear one is."""
    monkeypatch.setitem(FITTED, 'a_fitted_model', FITTED_MODEL)
    written: list[Any] = []

    async def rules(*_a: Any) -> list[Any]:
        return [RULE]

    async def space(_target: Any) -> Any:
        return SimpleNamespace(model_key='a_fitted_model')

    async def stored(_s: Any, _p: Any, keys: Any) -> list[FaceRow]:
        blurred = {
            1: FaceRow(1, f'{1:032x}', 101, 0.5, 20),
            2: FaceRow(2, f'{2:032x}', 102, 0.9, 80),
        }
        return [blurred[k] for k in sorted(keys)]

    async def no_refusals(*_a: Any) -> dict[int, set[int]]:
        return {}

    async def nobody_near(*_a: Any, **_k: Any) -> set[int]:
        return set()

    async def lock_rule(*_a: Any) -> bool:
        return True

    async def write(_s: Any, _p: Any, rule_key: int, person: int, rows: Any) -> int:
        written.extend(rows)
        return len(rows)

    monkeypatch.setattr(review_repo, 'person_rules', rules)
    monkeypatch.setattr(sweep, 'embedding_space', space)
    monkeypatch.setattr(sweep, 'faces_by_key', stored)
    monkeypatch.setattr(sweep, 'refusals', no_refusals)
    monkeypatch.setattr(sweep_repo, 'photos_near_person', nobody_near)
    monkeypatch.setattr(sweep_repo, 'lock_rule', lock_rule)
    monkeypatch.setattr(sweep_repo, 'write_candidates', write)
    near = _unit(0.33, np.sqrt(1 - 0.33**2), 0)  # 0.33 to the person's single reference direction
    got = asyncio.run(
        sweep.inherit_candidates(
            NO_SESSION,
            PROJECT,
            _faces(1, 2),
            {1: near, 2: near},
            ([50], {0: _unit(1, 0, 0)}),
            NO_DECISIONS,
            {},
        )
    )
    assert got == 1
    assert [(photo, face, evidence) for photo, face, evidence, _ in written] == [(102, 2, 'face')]


def test_a_library_with_no_person_rule_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _Spy(monkeypatch, [], 'a_fitted_model')
    assert _call(_faces(1), {1: _unit(1, 0, 0)}, {}) == 0
    assert spy.written == []


def test_a_face_model_with_no_fitted_thresholds_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _Spy(monkeypatch, [RULE], 'a_model_nobody_fitted')
    assert _call(_faces(1), {1: _unit(1, 0, 0)}, {}) == 0
    assert spy.written == []


def test_a_person_with_no_reference_face_yet_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(FITTED, 'a_fitted_model', FITTED_MODEL)
    spy = _Spy(monkeypatch, [RULE], 'a_fitted_model')
    assert (
        asyncio.run(
            sweep.inherit_candidates(
                NO_SESSION, PROJECT, _faces(1), {1: _unit(1, 0, 0)}, ([], {}), NO_DECISIONS, {}
            )
        )
        == 0
    )
    assert spy.written == []


# --- against PostgreSQL (pending the wave run) --------------------------------------------------------


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    from db._library_people_seed import new_people_world

    return new_people_world(pg)


def _noon(minute: int) -> dt.datetime:
    return dt.datetime.combine(dt.date(2019, 6, 1), dt.time(12, minute))


def _resolved(w: PeopleWorld) -> Any:
    from src.domain.embedding_spaces import ResolvedSpace, Target

    return ResolvedSpace(
        space_key=w.space.space_key,
        target=Target.FACE,
        vector_field=w.space.vector_field,
        dim=w.space.dim,
        model_key='arcface_w600k_r50',
        model_version=1,
        triton_image_model=None,
        triton_text_model=None,
        vector_table=w.space.vector_table,
        input_size=None,
    )


def _library_with_excluded_person(w: PeopleWorld, monkeypatch: pytest.MonkeyPatch) -> int:
    """A person of three reference faces on photos taken at noon, hidden by a rule."""
    from db._library_people_seed import look, put_faces

    from src.schemas.curation.library_curate import ExclusionRuleCreate, PersonSubject
    from src.services.library import exclusions

    async def space(_target: Any) -> Any:
        return _resolved(w)

    monkeypatch.setattr(sweep, 'embedding_space', space)
    person = w.person()
    for i, face in enumerate(put_faces(w, [(look(0), n) for n in (1, 2, 3)])):
        w.assign(face, person)
        w.prototype(face, person)
        w.sql(
            'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
            'VALUES (%s, %s, %s, 1, now()) ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
            w.photo(1 + i), w.project, _noon(i),
        )  # fmt: skip
    (wire,) = w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0]
    request = ExclusionRuleCreate(
        subject_kind='person', subject=PersonSubject(person_id=str(wire)), level='hide'
    )
    w.run(lambda s: exclusions.create_rule(s, w.project, request))
    return person


def _new_face(w: PeopleWorld, cosine: float, minute: int) -> tuple[int, int]:
    from db._library_people_seed import blend, look, put_faces

    (face,) = put_faces(w, [(blend(look(0), look(9), cosine), 50 + minute)])
    photo = w.photo(50 + minute)
    w.sql(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        'VALUES (%s, %s, %s, 1, now()) ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
        photo, w.project, _noon(minute),
    )  # fmt: skip
    w.pending([photo])
    return face, photo


def _assign(w: PeopleWorld, photos: list[int]) -> None:
    from src.services.face_identity.assignment import assign_new_faces

    w.run(lambda session: assign_new_faces(session, w.project, photos))


def _candidate_faces(w: PeopleWorld) -> list[tuple[int, str]]:
    """The candidates of this world's library: the database is shared with every other test's library."""
    return [
        (int(r[0]), str(r[1]))
        for r in w.sql(
            'SELECT face_key, evidence FROM exclusion_candidates WHERE project_id = %s '
            'ORDER BY face_key',
            w.project,
        )
    ]


@pytest.mark.db
def test_a_new_face_in_the_context_band_next_to_the_person_is_a_candidate_at_once(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _library_with_excluded_person(w, monkeypatch)
    pair = FITTED['arcface_w600k_r50']
    face, photo = _new_face(w, pair.floor + 0.01, minute=5)
    _assign(w, [photo])
    assert _candidate_faces(w) == [(face, 'context')]
    assert w.ledger(photo) == 'done'


@pytest.mark.db
def test_the_photo_of_such_a_face_is_in_no_list_once_it_is_processed(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    _library_with_excluded_person(w, monkeypatch)
    pair = FITTED['arcface_w600k_r50']
    _, photo = _new_face(w, pair.floor + 0.01, minute=5)
    _assign(w, [photo])

    async def listed(session: Any) -> list[int]:
        scope = await query.library_scope(session, w.project)
        page = await query.page_keys(
            session, scope, query.ListSpec(LibraryFilterSpec()), cursor=None, limit=100
        )
        return list(page.photo_keys)

    assert photo not in w.run(listed)


@pytest.mark.db
def test_a_new_face_the_assignment_places_in_the_question_band_needs_no_row(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _library_with_excluded_person(w, monkeypatch)
    face, photo = _new_face(w, 0.40, minute=5)
    _assign(w, [photo])
    assert w.state(face)[1] == 'suggested'
    assert _candidate_faces(w) == []


@pytest.mark.db
def test_a_new_face_in_the_band_with_no_photo_of_the_person_close_by_is_no_candidate(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _library_with_excluded_person(w, monkeypatch)
    pair = FITTED['arcface_w600k_r50']
    _, photo = _new_face(w, pair.floor + 0.01, minute=59)
    _assign(w, [photo])
    assert _candidate_faces(w) == []
