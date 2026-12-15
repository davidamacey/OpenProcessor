"""The body link of a person rule: switch, cut, events and what is never proposed.

Offline: the pure rules, the setting that turns the step off, the refusal of a crop model with no fitted
cut, and that a search for one anchor can only reach boxes of that anchor's event. The database cases at
the end (pending the wave run, PostgreSQL 18) write the candidate rows: a photo the person's own face
covers or one a person decided for the rule is never written, and a repeat writes nothing.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.db.repos import exclusion_body_link as repo
from src.domain import exclusion_body_link as rules
from src.domain.job_failure import JobFailedError
from src.services.library import exclusion_body_link as link, exclusion_sweep as sweep
from tests._fake_args import fake_job_context, fake_resolved_space


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from db._library_people_seed import PeopleWorld

PROJECT = uuid.UUID(int=5)
RULE_KEY, PERSON = 11, 22
CROP_MODEL = 'a_crop_model'


class _Job:
    """The part of a job context the link reads."""

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


# --- the pure rules -----------------------------------------------------------------------------


def test_a_crop_model_with_no_fitted_cut_is_refused_by_name() -> None:
    with pytest.raises(rules.NoBodyCutError, match='a_model_nobody_fitted'):
        rules.body_cut_for('a_model_nobody_fitted')


def test_a_fitted_cut_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rules, 'BODY_CUTS', ((CROP_MODEL, 0.8),))
    assert rules.body_cut_for(CROP_MODEL) == 0.8


def test_anchors_are_grouped_by_event() -> None:
    grouped = rules.anchors_by_event([(2, 30, 300), (1, 10, 100), (2, 20, 200)])
    assert {e: [a.item_key for a in anchors] for e, anchors in grouped.items()} == {
        1: [10],
        2: [20, 30],
    }


def test_a_photo_is_linked_by_its_best_box_at_or_above_the_cut() -> None:
    rows = rules.linked_photos(
        {1: 0.70, 2: 0.90, 3: 0.50, 4: 0.80}, {1: 100, 2: 100, 3: 300, 4: 200, 9: 400}, cut=0.7
    )
    assert rows == [(100, 0.90), (200, 0.80)]


def test_a_box_with_no_photo_is_left_out() -> None:
    assert rules.linked_photos({5: 0.99}, {}, cut=0.5) == []


# --- the switch and the cut -----------------------------------------------------------------------


def _off(monkeypatch: pytest.MonkeyPatch, *, on: bool) -> None:
    async def setting(_project: uuid.UUID) -> bool:
        return on

    monkeypatch.setattr(link, 'enabled', setting)


def test_with_the_setting_off_the_link_asks_for_nothing_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _off(monkeypatch, on=False)

    async def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('the link touched the store while the setting is off')

    for name in ('embedding_space', '_write', '_neighbours'):
        monkeypatch.setattr(link, name, boom)
    out = asyncio.run(
        link.link_bodies(fake_job_context(_Job()), PROJECT, rule_key=RULE_KEY, person_key=PERSON)
    )
    assert out == {}


def test_a_sweep_calls_the_link_only_for_a_finished_sweep_and_merges_its_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, int]] = []

    async def space(_target: Any) -> Any:
        return SimpleNamespace(model_key='arcface_w600k_r50')

    async def target(*_a: Any) -> Any:
        return SimpleNamespace(rule_key=RULE_KEY, person_key=PERSON)

    async def audit(*_a: Any) -> None:
        return None

    async def linked(_ctx: Any, _project: Any, rule: int, person: int) -> dict[str, Any]:
        calls.append({'rule_key': rule, 'person_key': person})
        return {'body': {'photos': 3}}

    monkeypatch.setattr(sweep, 'embedding_space', space)
    monkeypatch.setattr(sweep, '_target', target)
    monkeypatch.setattr(sweep, '_audit', audit)
    monkeypatch.setattr(sweep.body_link, 'link_bodies', linked)
    for status in ('done', 'cancelled'):

        async def swept(*_a: Any, status: str = status) -> dict[str, Any]:
            return {'status': status}

        monkeypatch.setattr(sweep, '_sweep', swept)
        result = asyncio.run(sweep.sweep_rule(fake_job_context(_Job()), PROJECT, uuid.UUID(int=6)))
        assert ('body' in result) is (status == 'done')
    assert calls == [{'rule_key': RULE_KEY, 'person_key': PERSON}]


def test_a_crop_model_with_no_cut_fails_the_sweep_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _off(monkeypatch, on=True)

    async def space(_target: Any) -> Any:
        return SimpleNamespace(model_key='a_model_nobody_fitted')

    monkeypatch.setattr(link, 'embedding_space', space)
    job = fake_job_context(_Job())
    with pytest.raises(JobFailedError) as refused:
        asyncio.run(link.link_bodies(job, PROJECT, rule_key=RULE_KEY, person_key=PERSON))
    assert refused.value.code == 'body_cut_missing'
    assert 'a_model_nobody_fitted' in str(refused.value)


# --- a link never crosses events ------------------------------------------------------------------


class _Ctx:
    async def __aenter__(self) -> _Ctx:
        return self

    async def __aexit__(self, *_a: object) -> None:
        return None


def test_the_search_of_an_anchor_is_filtered_to_the_event_of_that_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searched: list[tuple[str, int]] = []

    @asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> AsyncIterator[None]:
        yield

    async def search(_s: Any, _p: Any, _space: Any, vector: str, flt: Any, **_k: Any) -> Any:
        searched.append((vector, flt.params['xb_event']))
        return SimpleNamespace(
            hits=[SimpleNamespace(item_key=1000 + flt.params['xb_event'], score=0.9)]
        )

    monkeypatch.setattr(link, 'async_session_factory', lambda: lambda: _Ctx())
    monkeypatch.setattr(link, 'project_tx', tx)
    monkeypatch.setattr(link, 'search_space', search)
    events = rules.anchors_by_event([(1, 10, 100), (2, 20, 200)])
    vectors = {10: np.array([1.0, 0.0]), 20: np.array([0.0, 1.0])}
    best = asyncio.run(
        link._neighbours(
            fake_job_context(_Job()),
            PROJECT,
            fake_resolved_space(SimpleNamespace()),
            (RULE_KEY, PERSON),
            events,
            vectors,
        )
    )
    assert sorted(searched, key=lambda s: s[1]) == [
        (link.vector_literal([1.0, 0.0]), 1),
        (link.vector_literal([0.0, 1.0]), 2),
    ]
    assert best == {1001: 0.9, 1002: 0.9}


def test_the_target_filter_names_the_event_and_what_is_never_proposed() -> None:
    flt = repo.target_filter(event=7, rule=RULE_KEY, person=PERSON)
    assert flt.params['xb_event'] == 7
    assert 'xm.entity_key = :xb_event' in flt.where
    assert 'photo_exclusions' in flt.where  # a photo a person decided for the rule
    assert 'NOT EXISTS (SELECT 1 FROM photo_state xp' in flt.where  # a photo in the trash
    assert 'person_state = ANY' in flt.where  # a photo the person's own face already covers


# --- against PostgreSQL (pending the wave run) --------------------------------------------------------


def _rule(w: PeopleWorld, person: int) -> int:
    w.sql(
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, 'person', jsonb_build_object('entity_key', %s::bigint), 'hide', 1)",
        w.project, person,
    )  # fmt: skip
    return int(
        w.sql('SELECT max(rule_key) FROM exclusion_rules WHERE project_id = %s', w.project)[0][0]
    )


def _written(w: PeopleWorld, rule: int) -> list[tuple[int, str, Any, float]]:
    return [
        (int(r[0]), str(r[1]), r[2], round(float(r[3]), 3))
        for r in w.sql(
            'SELECT photo_key, evidence, face_key, score FROM exclusion_candidates '
            'WHERE rule_key = %s ORDER BY photo_key',
            rule,
        )
    ]


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    from db._library_people_seed import new_people_world

    return new_people_world(pg)


@pytest.mark.db
def test_a_body_candidate_is_one_photo_row_without_a_face_and_a_repeat_changes_nothing(
    w: PeopleWorld,
) -> None:
    person = w.person()
    rule = _rule(w, person)
    first, second = w.photo(1), w.photo(2)
    assert (
        w.run(
            lambda s: repo.write_candidates(
                s, w.project, rule, person, [(first, 0.8), (second, 0.7)]
            )
        )
        == 2
    )
    assert _written(w, rule) == [(first, 'body', None, 0.8), (second, 'body', None, 0.7)]
    assert (
        w.run(
            lambda s: repo.write_candidates(
                s, w.project, rule, person, [(first, 0.8), (second, 0.7)]
            )
        )
        == 0
    )
    assert w.run(lambda s: repo.write_candidates(s, w.project, rule, person, [(first, 0.85)])) == 1
    assert _written(w, rule)[0] == (first, 'body', None, 0.85)


@pytest.mark.db
@pytest.mark.parametrize('decision', ['forced', 'released'])
def test_a_photo_a_person_decided_for_the_rule_is_not_proposed_again(
    w: PeopleWorld, decision: str
) -> None:
    person = w.person()
    rule = _rule(w, person)
    decided, open_photo = w.photo(1), w.photo(2)
    w.sql(
        'INSERT INTO photo_exclusions (photo_key, project_id, rule_key, decision) '
        'VALUES (%s, %s, %s, %s)',
        decided, w.project, rule, decision,
    )  # fmt: skip
    w.run(
        lambda s: repo.write_candidates(
            s, w.project, rule, person, [(decided, 0.9), (open_photo, 0.8)]
        )
    )
    assert [row[0] for row in _written(w, rule)] == [open_photo]


@pytest.mark.db
def test_a_photo_the_persons_own_face_covers_is_not_a_body_candidate(w: PeopleWorld) -> None:
    from db._library_people_seed import look, put_faces

    person = w.person()
    rule = _rule(w, person)
    (own,) = put_faces(w, [(look(0), 1)])
    w.assign(own, person)
    covered, other = w.photo(1), w.photo(2)
    w.run(
        lambda s: repo.write_candidates(s, w.project, rule, person, [(covered, 0.9), (other, 0.8)])
    )
    assert [row[0] for row in _written(w, rule)] == [other]
