"""The sweep of a person rule: what it refuses, what it records, and (pending the wave run, against
PostgreSQL 18) the candidates it writes.

Offline: the job kind, the refusals of a face model with no fitted thresholds and of a library with no
face space (each fails the job with a code that names it and records a ``failed`` audit row), a rule
that is gone, and the nightly rule for which rule is swept again. The database cases at the end seed a
person with faces of known cosine to its own, run the sweep and read ``exclusion_candidates``.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.job_kinds import KINDS
from src.config.task_routes import ROUTES
from src.core.exceptions import RequestRejectedError
from src.domain.embedding_spaces import EmbeddingSpaceError, ResolvedSpace, Target
from src.domain.exclusion_thresholds import FITTED
from src.domain.job_failure import JobFailedError
from src.schemas.curation.library_curate import ExclusionRuleCreate, PersonSubject
from src.services.library import exclusion_sweep as sweep
from tests._fake_args import fake_job_context, fake_session


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld

PROJECT = uuid.UUID(int=5)
RULE = uuid.UUID(int=6)
FACE_MODEL = 'arcface_w600k_r50'


def test_the_sweep_is_one_active_job_per_rule_on_the_library_queue() -> None:
    kind = KINDS['library_exclusion_sweep']
    assert (kind.exclusive_group, kind.exclusive_scope) == ('library_exclusion_sweep', 'rule_id')
    assert ROUTES[kind.task_name] == kind.queue


def _spy(monkeypatch: pytest.MonkeyPatch, model: str | EmbeddingSpaceError) -> list[str | None]:
    """A sweep whose face space is ``model`` (or refuses), recording each failed audit row it writes."""
    failed: list[str | None] = []

    async def space(_target: Target) -> Any:
        if isinstance(model, EmbeddingSpaceError):
            raise model
        return SimpleNamespace(model_key=model)

    async def audit_failed(_project: uuid.UUID, _rule: uuid.UUID, face_model: str | None) -> None:
        failed.append(face_model)

    monkeypatch.setattr(sweep, 'embedding_space', space)
    monkeypatch.setattr(sweep, '_audit_failed', audit_failed)
    return failed


def test_a_face_model_with_no_fitted_thresholds_fails_the_sweep_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = _spy(monkeypatch, 'a_model_nobody_fitted')
    with pytest.raises(JobFailedError) as refused:
        asyncio.run(sweep.sweep_rule(fake_job_context(None), PROJECT, RULE))
    assert refused.value.code == 'exclusion_thresholds_missing'
    assert 'a_model_nobody_fitted' in str(refused.value)
    assert failed == ['a_model_nobody_fitted']


def test_a_library_with_no_face_space_fails_the_sweep_with_its_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = _spy(monkeypatch, EmbeddingSpaceError('embedding_space_not_found', 'no face space'))
    with pytest.raises(JobFailedError) as refused:
        asyncio.run(sweep.sweep_rule(fake_job_context(None), PROJECT, RULE))
    assert refused.value.code == 'no_face_space'
    assert failed == [None]


def test_a_rule_deleted_before_the_sweep_ends_it_without_a_failed_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = _spy(monkeypatch, FACE_MODEL)

    async def no_rule(*_a: Any) -> None:
        return None

    monkeypatch.setattr(sweep, '_target', no_rule)
    assert asyncio.run(sweep.sweep_rule(fake_job_context(None), PROJECT, RULE)) == {
        'status': 'gone'
    }
    assert failed == []


def test_a_sweep_that_dies_midway_records_a_failed_row(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _spy(monkeypatch, FACE_MODEL)

    async def target(*_a: Any) -> Any:
        return SimpleNamespace()

    async def broken(*_a: Any) -> dict[str, Any]:
        raise OSError('the face space is unreachable')

    monkeypatch.setattr(sweep, '_target', target)
    monkeypatch.setattr(sweep, '_sweep', broken)
    with pytest.raises(OSError, match='unreachable'):
        asyncio.run(sweep.sweep_rule(fake_job_context(None), PROJECT, RULE))
    assert failed == [FACE_MODEL]


@pytest.mark.parametrize(
    ('prior', 'changed', 'expected'),
    [
        (None, False, True),
        (('2026-11-24', 'failed'), False, True),
        (('2026-11-24', 'done'), True, True),
        (('2026-11-24', 'done'), False, False),
    ],
)
def test_a_rule_is_swept_again_when_it_never_ran_failed_or_its_person_changed(
    prior: tuple[str, str] | None, changed: bool, expected: bool
) -> None:
    assert sweep.needs_sweep(prior, changed) is expected


def test_a_malformed_rule_id_is_a_404_not_a_server_error() -> None:
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(sweep.start_sweep(fake_session(), PROJECT, 'not-a-uuid'))
    assert refused.value.status_code == 404


# --- against PostgreSQL (pending the wave run) --------------------------------------------------------


class _Job:
    """The part of a job context a sweep reads."""

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


def _resolved(w: PeopleWorld) -> ResolvedSpace:
    return ResolvedSpace(
        space_key=w.space.space_key,
        target=Target.FACE,
        vector_field=w.space.vector_field,
        dim=w.space.dim,
        model_key=FACE_MODEL,
        model_version=1,
        triton_image_model=None,
        triton_text_model=None,
        vector_table=w.space.vector_table,
        input_size=None,
    )


def _make_rule(w: PeopleWorld, person: int) -> str:
    from src.services.library import exclusions

    (wire,) = w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0]
    request = ExclusionRuleCreate(
        subject_kind='person', subject=PersonSubject(person_id=str(wire)), level='hide'
    )
    created = w.run(lambda s: exclusions.create_rule(s, w.project, request))
    return created.rule.rule_id


def _candidates(w: PeopleWorld, rule_id: str) -> list[tuple[int, str, float]]:
    return [
        (int(r[0]), str(r[1]), round(float(r[2]), 3))
        for r in w.sql(
            'SELECT c.face_key, c.evidence, c.score FROM exclusion_candidates c '
            'JOIN exclusion_rules r ON r.rule_key = c.rule_key WHERE r.rule_id = %s '
            'ORDER BY c.face_key',
            rule_id,
        )
    ]


def _candidate_rows(w: PeopleWorld) -> list[tuple[int, float]]:
    """Every candidate of this world's library: the database holds the libraries of every other test."""
    return [
        (int(r[0]), float(r[1]))
        for r in w.sql(
            'SELECT candidate_key, score FROM exclusion_candidates WHERE project_id = %s '
            'ORDER BY candidate_key',
            w.project,
        )
    ]


def _audit_states(w: PeopleWorld) -> list[str]:
    """The sweep state of every audit row of this world's library, oldest first."""
    return [
        str(r[0])
        for r in w.sql(
            'SELECT sweep_state FROM exclusion_audit WHERE project_id = %s ORDER BY audit_key',
            w.project,
        )
    ]


def _swept(w: PeopleWorld, monkeypatch: pytest.MonkeyPatch, rule_id: str) -> dict[str, Any]:
    async def space(_target: Target) -> ResolvedSpace:
        return _resolved(w)

    monkeypatch.setattr(sweep, 'embedding_space', space)

    async def go() -> dict[str, Any]:
        with w.bound():
            return await sweep.sweep_rule(fake_job_context(_Job()), w.project, uuid.UUID(rule_id))

    return asyncio.run(go())


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    from db._library_people_seed import new_people_world

    return new_people_world(pg)


@pytest.mark.db
def test_a_sweep_writes_the_faces_above_the_threshold_and_not_the_ones_below(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from db._library_people_seed import blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    own = put_faces(w, [(look(0), 1), (look(0), 2), (look(0), 3)])
    person = w.person()
    for face in own:
        w.assign(face, person)
    above, band, below = put_faces(
        w,
        [
            (blend(look(0), look(5), pair.t_exclude + 0.1), 10),
            (blend(look(0), look(6), pair.floor + 0.01), 11),
            (blend(look(0), look(7), pair.floor - 0.1), 12),
        ],
    )
    rule = _make_rule(w, person)
    result = _swept(w, monkeypatch, rule)
    assert result['status'] == 'done'
    got = {face: evidence for face, evidence, _ in _candidates(w, rule)}
    assert got.get(above) == 'face'
    assert below not in got
    assert band not in got  # in the context band, and the person has no photo close in time


@pytest.mark.db
def test_a_sweep_keeps_a_band_face_only_when_the_person_is_in_a_photo_close_by(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from db._library_people_seed import blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    (own,) = put_faces(w, [(look(0), 1)])
    person = w.person()
    w.assign(own, person)
    near, far = put_faces(
        w,
        [
            (blend(look(0), look(5), pair.floor + 0.01), 2),
            (blend(look(0), look(6), pair.floor + 0.01), 3),
        ],
    )
    w.sql(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        "SELECT p, %s, t, 1, now() FROM (VALUES (%s, '2019-06-01 12:00'::timestamp), "
        "(%s, '2019-06-01 12:05'::timestamp), (%s, '2019-06-03 12:00'::timestamp)) v(p, t) "
        'ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
        w.project, w.photo(1), w.photo(2), w.photo(3),
    )  # fmt: skip
    rule = _make_rule(w, person)
    _swept(w, monkeypatch, rule)
    got = {face: evidence for face, evidence, _ in _candidates(w, rule)}
    assert got == {near: 'context'}
    assert far not in got


@pytest.mark.db
def test_a_face_rejected_for_the_person_is_never_a_candidate(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from db._library_people_seed import blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    (own,) = put_faces(w, [(look(0), 1)])
    person = w.person()
    w.assign(own, person)
    refused, wanted = put_faces(
        w,
        [
            (blend(look(0), look(5), pair.t_exclude + 0.2), 2),
            (blend(look(0), look(6), pair.t_exclude + 0.2), 3),
        ],
    )
    w.reject(refused, person)
    rule = _make_rule(w, person)
    _swept(w, monkeypatch, rule)
    assert [face for face, _, _ in _candidates(w, rule)] == [wanted]


@pytest.mark.db
def test_a_second_sweep_changes_nothing(w: PeopleWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    from db._library_people_seed import blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    (own,) = put_faces(w, [(look(0), 1)])
    person = w.person()
    w.assign(own, person)
    put_faces(w, [(blend(look(0), look(5), pair.t_exclude + 0.1), 2)])
    rule = _make_rule(w, person)
    _swept(w, monkeypatch, rule)
    first = _candidate_rows(w)
    assert first
    again = _swept(w, monkeypatch, rule)
    assert again['written'] == 0
    assert _candidate_rows(w) == first
    assert _audit_states(w) == ['done', 'done']


@pytest.mark.db
def test_an_unfitted_face_model_leaves_a_failed_audit_row_and_no_candidate(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from db._library_people_seed import look, put_faces

    (own,) = put_faces(w, [(look(0), 1)])
    person = w.person()
    w.assign(own, person)
    rule = _make_rule(w, person)
    monkeypatch.delitem(FITTED, FACE_MODEL)
    with pytest.raises(JobFailedError):
        _swept(w, monkeypatch, rule)
    assert _candidates(w, rule) == []
    assert _audit_states(w) == ['failed']


@pytest.mark.db
def test_a_person_rule_create_starts_the_sweep_and_answers_its_job(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    (wire,) = w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', w.person())[0]
    request = ExclusionRuleCreate(
        subject_kind='person', subject=PersonSubject(person_id=str(wire)), level='hide'
    )
    created = w.run(lambda s: sweep.create_rule(s, w.project, request))
    assert created.sweep_job_id is not None
    (job,) = w.sql('SELECT kind FROM jobs WHERE id = %s', uuid.UUID(created.sweep_job_id))
    assert job[0] == 'library_exclusion_sweep'


# The scorer: the cosine to the centroid of the person's faces, and the strict cosine of a face that fails
# the quality gate (pending the wave run, against PostgreSQL 18).


def _own_faces(w: PeopleWorld, vectors: list[Any]) -> tuple[int, list[int]]:
    from db._library_people_seed import put_faces

    own = put_faces(w, [(v, 1 + i) for i, v in enumerate(vectors)])
    person = w.person()
    for face in own:
        w.assign(face, person)
    return person, own


@pytest.mark.db
def test_a_face_that_matches_only_one_outlier_seed_is_not_a_candidate(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from db._library_people_seed import blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    person, _ = _own_faces(w, [look(0)] * 29 + [look(1)])
    near_outlier, near_centre = put_faces(
        w,
        [
            (
                blend(look(1), look(5), pair.t_exclude + 0.05),
                40,
            ),  # best single match is above t_exclude
            (blend(look(0), look(6), pair.t_exclude + 0.05), 41),
        ],
    )
    rule = _make_rule(w, person)
    _swept(w, monkeypatch, rule)
    got = {face for face, _, _ in _candidates(w, rule)}
    assert near_centre in got
    assert near_outlier not in got


@pytest.mark.db
def test_a_masked_only_person_does_not_sweep_in_blurred_crops_or_unrelated_faces(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The person's faces share one look (the mask) and differ in little else: each junk face matches
    one seed only, as the real masked group's neighbours did."""
    from db._library_people_seed import BLURRED, GOOD, blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    seeds = [blend(look(0), look(1 + i), 0.5) for i in range(20)]
    person, _ = _own_faces(w, seeds)
    one_seed = blend(seeds[5], look(100), pair.t_exclude + 0.1)
    blurred = put_faces(w, [(one_seed, 40)], quality=BLURRED)
    clear = put_faces(w, [(blend(seeds[6], look(101), pair.t_exclude + 0.1), 41)], quality=GOOD)
    rule = _make_rule(w, person)
    _swept(w, monkeypatch, rule)
    assert {face for face, _, _ in _candidates(w, rule)}.isdisjoint({*blurred, *clear})


@pytest.mark.db
def test_a_face_that_fails_the_gate_is_a_candidate_only_from_the_strict_cosine(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from db._library_people_seed import BLURRED, GOOD, blend, look, put_faces

    pair = FITTED[FACE_MODEL]
    person, _ = _own_faces(w, [look(0)] * 3)
    (weak,) = put_faces(w, [(blend(look(0), look(5), pair.t_exclude + 0.02), 40)], quality=BLURRED)
    (strong,) = put_faces(w, [(blend(look(0), look(6), pair.t_strict + 0.02), 41)], quality=BLURRED)
    (clear,) = put_faces(w, [(blend(look(0), look(7), pair.t_exclude + 0.02), 42)], quality=GOOD)
    rule = _make_rule(w, person)
    _swept(w, monkeypatch, rule)
    got = {face: evidence for face, evidence, _ in _candidates(w, rule)}
    assert got.get(clear) == 'face'
    assert got.get(strong) == 'face'
    assert weak not in got  # in the context band at most, and the person has no photo close in time
