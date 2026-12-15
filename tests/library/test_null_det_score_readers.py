"""Every reader of ``faces.det_score`` takes a NULL on purpose (chapter 9, lane L-DF).

A face with no detection score is a person's own box (one they drew, or a file named): it passes the
detection gate as confirmed, never by a score, it is served with no confidence (null), and it sorts after the scored
faces. One test per reader the INTERFACE note (after lane B9) names. The two ordering statements have
their database case at the end (pending the wave run, PostgreSQL 18).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from src.db.repos import (
    core_people_reads as people_reads,
    core_reads as reads,
    exclusion_body_link as body_link_repo,
    exclusion_sweep as sweep_repo,
    person_faces as repo,
)
from src.domain import person_identity as rules
from src.domain.exclusion_thresholds import Thresholds
from src.services import core_face_search, core_people, core_search
from src.services.face_identity.grouping import Decisions, World, plan_people
from src.services.library import exclusion_sweep as sweep
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.db.repos.vector_search import Hit


DIM = 8
OWN = (None, 80)
"""det_score and longest side of a person's own box: no score, a measured side."""


def _photo(n: int = 1) -> reads.PhotoRow:
    return reads.PhotoRow(
        n,
        uuid.UUID(int=n),
        None,
        None,
        400,
        300,
        10,
        dt.datetime(2020, 1, 1, tzinfo=dt.UTC),
        b'',
        f'p/{n}',
    )


# --- passes_gate (reached from the grouping run and the exclusion sweep) -----------------------------


def test_the_gate_lets_a_face_with_no_score_through_but_still_wants_a_measured_side() -> None:
    assert rules.passes_gate(None, 80)
    assert not rules.passes_gate(None, None)
    assert not rules.passes_gate(None, rules.GATE_MIN_SIDE_PX - 1)
    assert not rules.passes_gate(rules.GATE_MIN_DET_SCORE - 0.01, 80)  # a score still counts


def test_a_face_with_no_score_is_served_as_no_score() -> None:
    assert rules.shown_confidence(None) is None
    assert rules.shown_confidence(0.42) == 0.42


# --- person_faces.FaceRow (src/db/repos/person_faces.py:46,74,83,88,187) --------------------------------


def test_the_face_rows_of_the_people_service_keep_a_missing_score() -> None:
    rows = [
        SimpleNamespace(
            face_key=2,
            face_id=uuid.UUID(int=2),
            photo_key=9,
            det_score=None,
            side_px=80,
            video_frame_key=None,
        ),
        SimpleNamespace(
            face_key=1,
            face_id=uuid.UUID(int=1),
            photo_key=8,
            det_score=0.9,
            side_px=80,
            video_frame_key=None,
        ),
    ]
    got = repo._face_rows(rows)
    assert [(f.face_key, f.det_score) for f in got] == [(1, 0.9), (2, None)]


# --- grouping.plan_people (src/services/face_identity/grouping.py:301) -------------------------------


def test_a_face_with_no_score_forms_a_person_with_two_scored_faces() -> None:
    vector = np.zeros(DIM, np.float32)
    vector[0] = 1.0
    rows = [
        repo.FaceRow(100, uuid.uuid4().hex, 10, 0.9, 80),
        repo.FaceRow(101, uuid.uuid4().hex, 11, 0.9, 80),
        repo.FaceRow(102, uuid.uuid4().hex, 12, None, 80),
    ]
    plan = plan_people(World(rows, np.stack([vector] * 3)), set())
    placed = {e.face_key for e in plan.edges if e.analyser == repo.PLACING[0]}
    assert placed == {100, 101, 102}


# --- exclusion_sweep.candidates_of (src/services/library/exclusion_sweep.py:294) ---------------------


def test_the_sweep_counts_a_face_with_no_score_as_recognisable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stored(_s: Any, _p: Any, keys: Any) -> list[repo.FaceRow]:
        return [repo.FaceRow(k, f'{k:032x}', 100 + k, None, 80) for k in sorted(keys)]

    async def nobody_refused(*_a: Any) -> dict[int, set[int]]:
        return {}

    async def nobody_near(*_a: Any, **_k: Any) -> set[int]:
        return set()

    monkeypatch.setattr(sweep, 'faces_by_key', stored)
    monkeypatch.setattr(sweep, 'refusals', nobody_refused)
    monkeypatch.setattr(sweep_repo, 'photos_near_person', nobody_near)
    thresholds = Thresholds(t_exclude=0.30, context_margin=0.04, t_strict=0.40)
    decisions = Decisions(merged={}, anchored_persons=set(), closed=set())
    # 0.33 reaches t_exclude, not t_strict: only a recognisable face is a candidate
    got = asyncio.run(
        sweep.candidates_of(fake_session(), uuid.UUID(int=1), 50, decisions, {1: 0.33}, thresholds)
    )
    assert [(c.face_key, c.evidence) for c in got] == [(1, 'face')]


# --- core_people_reads (src/db/repos/core_people_reads.py:48,144) ------------------------------------


def test_a_persons_face_row_keeps_a_missing_score() -> None:
    row = SimpleNamespace(
        face_id=uuid.UUID(int=1),
        bbox=[0.1, 0.1, 0.4, 0.4],
        det_score=None,
        quality=None,
        photo_key=3,
    )
    assert people_reads.person_face_row(row).det_score is None
    assert (
        people_reads.person_face_row(SimpleNamespace(**{**vars(row), 'det_score': 0.5})).det_score
        == 0.5
    )


# --- core_people.person_detail (src/services/core_people.py:186) -------------------------------------


def test_a_persons_detail_serves_a_face_with_no_score_as_null() -> None:
    face = people_reads.PersonFaceRow(uuid.UUID(int=1), (0.1, 0.1, 0.4, 0.4), None, None, 1)
    view = core_people.face_view(face, _photo(), None, None)
    assert view.confidence is None


# --- core_reads.FaceRow (src/db/repos/core_reads.py:47,158) -> core_search, core_face_search ---------


def _core_face(det: float | None) -> reads.FaceRow:
    return reads.FaceRow(1, uuid.UUID(int=1), 1, [0.1, 0.1, 0.4, 0.4], det, None, None)


def test_a_face_search_result_serves_a_face_with_no_score_as_null() -> None:
    hit = SimpleNamespace(score=0.8)
    assert core_search._face_result(cast('Hit', hit), _core_face(None), _photo()).confidence is None


def test_a_face_match_serves_a_face_with_no_score_as_null() -> None:
    assert core_face_search._face_match(0.8, _core_face(None), _photo()).confidence is None
    assert core_face_search._face_match(0.8, _core_face(0.4), _photo()).confidence == 0.4


# --- the ordering statements (exclusion_sweep.py:38, exclusion_body_link.py:64) ----------------------


def test_the_two_orderings_by_score_put_a_missing_score_last() -> None:
    assert 'f.det_score DESC NULLS LAST' in str(sweep_repo._SEEDS)
    assert 'f.det_score DESC NULLS LAST' in str(body_link_repo._ANCHORS)


@pytest.mark.db
def test_the_sweeps_seed_faces_come_best_detected_first_and_a_face_with_no_score_last(
    pg: Any, bound_async_engine: Any
) -> None:
    from db._library_people_seed import new_people_world, put_faces

    world = new_people_world(pg)
    person = world.person()
    scored = put_faces(world, [(np.eye(512, dtype=np.float32)[0], 1)], (0.9, 80))
    own = put_faces(world, [(np.eye(512, dtype=np.float32)[1], 2)], (0.5, 80))
    lower = put_faces(world, [(np.eye(512, dtype=np.float32)[2], 3)], (0.6, 80))
    world.sql('UPDATE faces SET landmarks = NULL, det_score = NULL WHERE face_key = %s', own[0])
    for face in (*scored, *own, *lower):
        world.assign(face, person)

    async def seeds(session: Any) -> list[int]:
        return await sweep_repo.seed_faces(session, world.project, person, limit=10)

    assert world.run(seeds) == [scored[0], lower[0], own[0]]
