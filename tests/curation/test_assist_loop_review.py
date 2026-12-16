"""The assist loop's review queues and decisions (``src/services/curation/assist_loop/review.py``).

The repositories are replaced by recorders: what is under test is the order of the steps, the lock
rule at write time, the one label operation, the stored decision, a repeated decision and a blind
audit that never carries a class. The SQL is held by ``tests/db/test_assist_loop_review_plans.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.db.repos import assist_loop_record as rows, assist_loop_reviews as reviews, photo_reads
from src.domain.claim_builders import ItemView
from src.schemas.curation.assist_loop import ReviewDecisionBody, ReviewDecisionIn
from src.services.curation.assist_loop import review
from src.services.curation.list_cursor import decode_cursor
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.UUID(int=9)
RUN = fake_as(
    rows.RunRow,
    SimpleNamespace(id=uuid.UUID(int=1), project_id=PROJECT, seed=42, job_id=uuid.UUID(int=2)),
)
SERVED = dt.datetime(2026, 12, 15, 10, 0, tzinfo=dt.UTC)


def _id(n: int) -> str:
    return uuid.UUID(int=n).hex


def _decision(n: int, decision: str = 'accept', *, queue: str = 'verify', name: str | None = None):
    return {
        'item_id': _id(n),
        'queue': queue,
        'decision': decision,
        'class_name': name,
        'served_at': SERVED.isoformat(),
        'active_ms': 4000,
    }


def _body(*decisions: dict[str, Any]) -> ReviewDecisionBody:
    return ReviewDecisionBody.model_validate({'decisions': list(decisions)})


class World:
    """The seams of the service: machine labels, stored decisions, the registry, the folded
    states the label write finds under the item lock, and what was written."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.facts: dict[str, tuple[str, str]] = {}
        self.stored: dict[tuple[str, str], reviews.StoredReview] = {}
        self.classes = {'car': (1, 'car'), 'truck': (2, 'truck')}
        self.states: dict[str, SimpleNamespace] = {}
        self.label_calls: list[list[str]] = []
        self.inserted: list[reviews.NewReview] = []
        self.acts: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []

        async def read(_session: Any, fn: Any) -> Any:
            return fn(None)

        async def registry(name: str) -> tuple[int, str] | None:
            return self.classes.get(name.lower().replace(' ', '_'))

        async def write_recorded(ids: list[str], *, op: Any, build_for: Any, job_id: Any) -> Any:
            self.label_calls.append(list(ids))
            assert op.kind == 'assist_loop_review'
            assert job_id is None
            build = await build_for(None, '00000000-0000-0000-0000-0000000000aa')
            written = []
            for crop_id in ids:
                view = ItemView(crop_id, 1, 0, (0.1, 0.1, 0.5, 0.5))
                act = build(SimpleNamespace(view=view, state=self.states[crop_id]))
                self.acts[crop_id] = act
                if not act.empty:
                    written.append(crop_id)
            return {'op_id': '00000000-0000-0000-0000-0000000000aa', 'updated_ids': written}

        def insert(_s: Any, _run: Any, new: Any, **_k: Any) -> set[tuple[str, str]]:
            self.inserted += list(new)
            return {(r.item_id, r.queue) for r in new}

        async def publish(kind: str, payload: dict[str, Any]) -> None:
            self.events.append((kind, payload))

        monkeypatch.setattr(review, '_read', read)
        monkeypatch.setattr(review, 'registry_item_class', registry)
        monkeypatch.setattr(review, 'write_recorded', write_recorded)
        monkeypatch.setattr(review.events, 'apublish', publish)
        monkeypatch.setattr(rows, 'machine_facts', lambda *_a, **_k: self.facts)
        monkeypatch.setattr(rows, 'machine_count', lambda *_a, **_k: 1000)
        monkeypatch.setattr(rows, 'pending_sizes', lambda *_a, **_k: (7, 30))
        monkeypatch.setattr(reviews, 'stored', lambda *_a, **_k: self.stored)
        monkeypatch.setattr(reviews, 'insert_reviews', insert)

    def label(self, n: int, machine: str = 'car', **state: Any) -> None:
        self.facts[_id(n)] = ('propagated', machine)
        self.states[_id(n)] = SimpleNamespace(
            excluded=False, class_source='assist_propagated', class_validated=False, holdout=False
        )
        self.states[_id(n)].__dict__.update(state)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


async def _decide(body: ReviewDecisionBody) -> Any:
    return await review.decide(fake_session(object()), RUN, body)


# ----------------------------------------------------------------------------- the decisions


@pytest.mark.asyncio
async def test_an_accepted_label_is_written_as_the_machine_class_in_one_operation(world) -> None:
    world.label(1)
    world.label(2, 'truck')

    answer = await _decide(_body(_decision(1), _decision(2)))

    assert world.label_calls == [sorted([_id(1), _id(2)])], 'one label operation for the batch'
    assert [r.status for r in answer.results] == ['recorded', 'recorded']
    assert [r.class_name for r in answer.results] == ['car', 'truck']
    assert answer.op_id is not None
    stored = {r.item_id: r for r in world.inserted}
    assert stored[_id(1)].decision == 'accept'
    assert stored[_id(1)].shown_class_name == 'car'
    assert stored[_id(1)].machine_class_name == 'car'
    assert str(stored[_id(1)].label_op_id) == answer.op_id
    claim = world.acts[_id(1)].claims[0]
    assert (claim.payload.class_name, claim.payload.label_source) == ('car', 'human')


@pytest.mark.asyncio
async def test_a_correction_labels_another_class_and_a_correction_to_the_same_class_is_an_accept(
    world,
) -> None:
    world.label(1, 'car')
    world.label(2, 'car')

    answer = await _decide(
        _body(_decision(1, 'correct', name='truck'), _decision(2, 'correct', name='Car'))
    )

    by_item = {r.item_id: r for r in answer.results}
    assert (by_item[_id(1)].decision, by_item[_id(1)].class_name) == ('correct', 'truck')
    assert (by_item[_id(2)].decision, by_item[_id(2)].class_name) == ('accept', 'car')


@pytest.mark.asyncio
async def test_a_locked_item_is_refused_and_nothing_is_written_for_it(world) -> None:
    world.label(1)
    world.label(2, class_source='human_batch')  # a person already owns this class
    world.label(3, holdout=True)
    world.label(4, class_source='external_label', class_validated=True)

    answer = await _decide(_body(*[_decision(n) for n in (1, 2, 3, 4)]))

    assert [(r.status, r.reason) for r in answer.results] == [
        ('recorded', None),
        ('refused', 'item_locked'),
        ('refused', 'item_locked'),
        ('refused', 'item_locked'),
    ]
    assert [r.item_id for r in world.inserted] == [_id(1)], 'a locked item gets no review row'
    for crop_id in (_id(2), _id(3), _id(4)):
        assert world.acts[crop_id].empty, 'no claim, no opinion: the person keeps the item'
    assert (answer.recorded, answer.repeated, answer.refused) == (1, 0, 3)


@pytest.mark.asyncio
async def test_a_repeated_decision_answers_the_stored_row_and_writes_nothing(world) -> None:
    world.label(1)
    world.stored[(_id(1), 'verify')] = reviews.StoredReview(
        _id(1), 'verify', 'correct', 'truck', uuid.UUID(int=77)
    )

    answer = await _decide(_body(_decision(1, 'accept')))

    (result,) = answer.results
    assert (result.status, result.decision, result.class_name) == ('repeated', 'correct', 'truck')
    assert world.label_calls == []
    assert world.inserted == []
    assert answer.op_id is None
    assert world.events == [], 'nothing changed, nothing announced'


@pytest.mark.asyncio
async def test_a_decision_for_something_that_is_no_label_of_this_loop_is_refused(world) -> None:
    answer = await _decide(_body(_decision(5)))

    assert (answer.results[0].status, answer.results[0].reason) == (
        'refused',
        'not_a_label_of_this_loop',
    )
    assert world.label_calls == []
    assert world.inserted == []


@pytest.mark.asyncio
async def test_a_class_the_project_does_not_have_is_refused_by_name(world) -> None:
    world.label(1, 'plane')
    world.label(2, 'car')

    answer = await _decide(_body(_decision(1), _decision(2, 'correct', name='boat')))

    assert [(r.status, r.reason) for r in answer.results] == [
        ('refused', 'class_not_in_registry'),
        ('refused', 'class_not_in_registry'),
    ]
    assert world.label_calls == []
    assert world.inserted == []


@pytest.mark.asyncio
async def test_reject_and_skip_are_recorded_without_a_label(world) -> None:
    world.label(1)
    world.label(2)

    answer = await _decide(_body(_decision(1, 'reject'), _decision(2, 'skip')))

    assert all(act.empty for act in world.acts.values()), 'only the lock state is read'
    assert answer.op_id is None
    assert [(r.decision, r.class_name) for r in answer.results] == [
        ('reject', None),
        ('skip', None),
    ]
    assert {r.human_class_name for r in world.inserted} == {None}
    assert {r.label_op_id for r in world.inserted} == {None}


@pytest.mark.asyncio
async def test_reject_and_skip_on_a_locked_item_are_refused_and_record_nothing(world) -> None:
    world.label(1, class_source='human_batch')
    world.label(2, holdout=True)
    world.label(3)

    answer = await _decide(
        _body(_decision(1, 'reject'), _decision(2, 'skip'), _decision(3, 'skip'))
    )

    assert [(r.status, r.reason) for r in answer.results] == [
        ('refused', 'item_locked'),
        ('refused', 'item_locked'),
        ('recorded', None),
    ]
    assert [r.item_id for r in world.inserted] == [_id(3)]
    assert all(act.empty for act in world.acts.values()), 'nothing is written for them'


@pytest.mark.asyncio
async def test_a_blind_audit_decision_stores_no_shown_class_and_agreement_is_an_accept(
    world,
) -> None:
    world.label(1, 'car')
    world.label(2, 'car')
    world.label(3, 'car')

    answer = await _decide(
        _body(
            _decision(1, 'correct', queue='blind_audit', name='car'),
            _decision(2, 'correct', queue='blind_audit', name='truck'),
            _decision(3, 'reject', queue='blind_audit'),
        )
    )

    stored = {r.item_id: r for r in world.inserted}
    assert {r.shown_class_name for r in stored.values()} == {None}, 'the blind audit shows none'
    assert stored[_id(1)].decision == 'accept', 'naming the machine class agrees with it'
    assert stored[_id(2)].decision == 'correct'
    assert stored[_id(3)].decision == 'reject'
    assert [r.status for r in answer.results] == ['recorded'] * 3


@pytest.mark.asyncio
async def test_a_blind_audit_answer_echoes_the_persons_own_decision_not_the_stored_one(
    world,
) -> None:
    world.label(1, 'car')
    world.label(2, 'car')
    world.stored[(_id(3), 'blind_audit')] = reviews.StoredReview(
        _id(3), 'blind_audit', 'accept', 'car', None
    )
    world.label(3, 'car')

    answer = await _decide(
        _body(
            _decision(1, 'correct', queue='blind_audit', name='car'),
            _decision(2, 'correct', queue='blind_audit', name='truck'),
            _decision(3, 'correct', queue='blind_audit', name='car'),
        )
    )

    assert [r.decision for r in answer.results] == ['correct'] * 3, 'no agreement is shown'
    assert [r.status for r in answer.results] == ['recorded', 'recorded', 'repeated']
    assert {r.item_id: r.decision for r in world.inserted}[_id(1)] == 'accept', 'still stored'


@pytest.mark.asyncio
async def test_one_event_announces_the_queue_sizes_after_a_batch(world) -> None:
    world.label(1)

    await _decide(_body(_decision(1)))

    ((kind, payload),) = world.events
    assert kind == 'assist_loop.review_queue'
    assert payload == {
        'loop_id': str(RUN.id),
        'pending_verify': 7,
        'pending_blind_audit': 30,
    }


# ------------------------------------------------------------------------- the wire body


def test_a_body_of_201_decisions_is_refused() -> None:
    many = [_decision(n) for n in range(1, 202)]

    with pytest.raises(ValidationError, match='at most 200'):
        _body(*many)
    assert len(_body(*many[:200]).decisions) == 200


@pytest.mark.parametrize(
    'bad',
    [
        _decision(1, 'accept', queue='blind_audit'),
        _decision(1, 'correct'),
        _decision(1, 'reject', name='car'),
        {**_decision(1), 'item_id': 'not-an-id'},
        {**_decision(1), 'active_ms': 600_001},
        {**_decision(1), 'served_at': '2026-12-15T10:00:00'},
    ],
)
def test_a_decision_the_queue_cannot_take_is_refused(bad) -> None:
    with pytest.raises(ValidationError):
        ReviewDecisionIn.model_validate(bad)


def test_one_decision_per_item_and_queue_in_a_batch() -> None:
    with pytest.raises(ValidationError, match='one decision per item'):
        _body(_decision(1), _decision(1, 'skip'))
    with pytest.raises(ValidationError, match='one decision per item'):
        _body(_decision(1), _decision(1, queue='blind_audit', name='car', decision='correct'))
    assert len(_body(_decision(1), _decision(2)).decisions) == 2


# ------------------------------------------------------------------------------ the queues


def _patch_thumbnails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def pictures(_s: Any, _p: Any, ids: Any) -> dict[str, Any]:
        return {i: photo_reads.CropPicture('cafe', 1) for i in ids}

    @asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    monkeypatch.setattr(review.photo_reads, 'crop_pictures', pictures)
    monkeypatch.setattr(review.db, 'project_tx', tx)
    monkeypatch.setattr(review, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(review, 'project_api_base', lambda: '/p')


@pytest.mark.asyncio
async def test_a_blind_audit_item_carries_no_class_and_the_server_stamps_served_at(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_thumbnails(monkeypatch)
    asked: dict[str, Any] = {}

    def blind(_s: Any, _r: Any, _p: Any, **kw: Any) -> list[rows.RandomAfter]:
        asked.update(kw)
        return [rows.RandomAfter(f'h{n}', _id(n)) for n in range(1, kw['limit'] + 1)]

    monkeypatch.setattr(rows, 'blind_rows', blind)

    page = await review.blind_page(fake_session(object()), RUN, cursor=None, limit=2)

    assert asked['sample'] == 30, 'at least 30 labels, from 1000 labels: 30 is the floor'
    assert [i.proposed_class_name for i in page.items] == [None, None]
    assert [i.source for i in page.items] == [None, None]
    assert all(i.served_at and i.thumbnail_url for i in page.items)
    assert page.pending is not None
    assert (page.pending.verify, page.pending.blind_audit) == (7, 30)
    assert page.next_cursor is not None
    assert decode_cursor(page.next_cursor, sort_id=review.BLIND_SORT) == [['h2', _id(2)]]


@pytest.mark.asyncio
async def test_the_blind_cursor_carries_the_sample_size_and_resumes_after_the_last_item(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_thumbnails(monkeypatch)
    calls: list[dict[str, Any]] = []

    def blind(_s: Any, _r: Any, _p: Any, **kw: Any) -> list[rows.RandomAfter]:
        calls.append(kw)
        return [rows.RandomAfter('h1', _id(1)), rows.RandomAfter('h2', _id(2))]

    monkeypatch.setattr(rows, 'blind_rows', blind)
    first = await review.blind_page(fake_session(object()), RUN, cursor=None, limit=1)
    monkeypatch.setattr(rows, 'machine_count', lambda *_a, **_k: 1 / 0)  # not counted again
    second = await review.blind_page(fake_session(object()), RUN, cursor=first.next_cursor, limit=1)

    assert calls[1]['after'] == rows.RandomAfter('h1', _id(1))
    assert calls[1]['sample'] == calls[0]['sample']
    assert second.pending is None, 'the sizes come with the first page only'


@pytest.mark.asyncio
async def test_a_verify_page_shows_the_class_and_mixes_in_the_random_share(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_thumbnails(monkeypatch)
    priority = [rows.MachineLabel(_id(n), 'car', 'propagated', 50, 0.9, 50) for n in range(1, 31)]
    random = [
        rows.MachineLabel(_id(100 + n), 'truck', 'direct', 0, 1.0, 5, f'h{n}') for n in range(3)
    ]
    seen: dict[str, Any] = {}

    def verify(_s: Any, _r: Any, _p: Any, **kw: Any) -> tuple[list[Any], list[Any]]:
        seen.update(kw)
        return priority[: kw['limit']], random

    monkeypatch.setattr(rows, 'verify_rows', verify)

    page = await review.verify_page(fake_session(object()), RUN, cursor=None, limit=25)

    ids = [i.crop_id for i in page.items]
    assert len(ids) == 25
    assert ids[20] == _id(100), 'one random label after every twenty priority labels'
    assert page.items[0].proposed_class_name == 'car'
    assert page.items[0].source == 'propagated'
    assert page.items[20].proposed_class_name == 'truck'
    assert (seen['cut'], seen['flag_salt']) == (3277, '42:verify-share:')
    assert page.next_cursor is not None
    after_p, after_r = decode_cursor(page.next_cursor, sort_id=review.VERIFY_SORT)
    assert after_p == [-50, 'car', -50, 0.9, _id(24)]
    assert after_r == ['h0', _id(100)]


@pytest.mark.asyncio
async def test_a_verify_cursor_resumes_each_stream_after_its_last_row(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_thumbnails(monkeypatch)
    sets: list[dict[str, Any]] = []

    def verify(_s: Any, _r: Any, _p: Any, **kw: Any) -> tuple[list[Any], list[Any]]:
        sets.append(kw)
        label = rows.MachineLabel(_id(len(sets)), 'car', 'direct', 0, 1.0, 5)
        return [label, label], []

    monkeypatch.setattr(rows, 'verify_rows', verify)
    first = await review.verify_page(fake_session(object()), RUN, cursor=None, limit=1)
    await review.verify_page(fake_session(object()), RUN, cursor=first.next_cursor, limit=1)

    assert sets[0]['after_priority'] is None
    assert sets[0]['after_random'] is None
    assert sets[1]['after_priority'] == rows.PriorityAfter(-5, 'car', 0, 1.0, _id(1))
    assert sets[1]['after_random'] is None


@pytest.mark.asyncio
async def test_a_cursor_of_another_queue_is_refused(world, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation.list_cursor import CursorError, encode_cursor

    foreign = encode_cursor('assist_loop_nodes', ['r1'])

    with pytest.raises(CursorError):
        await review.verify_page(fake_session(object()), RUN, cursor=foreign, limit=5)
    with pytest.raises(CursorError):
        await review.blind_page(fake_session(object()), RUN, cursor=foreign, limit=5)
