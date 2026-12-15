"""A person's box edits on claims: ``PUT /crops/{id}/regions`` (+ batch), ``PATCH .../regions/{box_id}``,
``POST /regions/batch_box_state``, ``PATCH region_meta`` and ``POST /regions/batch_status``.

The builders are tested on the rule they run (an item as the act sees it, ``seen_fakes``), the
fold on the rule that a person's box beats a later machine write, the routes on what they send to the
service and how the service answers. The transaction around the builders (the item lock, the
revision compared under it, the operation row rolled back on a refusal, the claim indexes) is
``tests/db/test_region_box_edits.py`` and ``tests/live/test_live_concurrent_claims.py``, pending
the wave run.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.seen_fakes import BOX, REGISTRY, SETTINGS, T0, seen
from src.core.exceptions import RequestRejectedError
from src.db.repos.region_results import plan_box_ids
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import BoxCreated, BoxStateSet, BoxTextSet
from src.domain.claims import Claim, ClaimDraft, commit
from src.domain.fold import fold_item
from src.domain.fold_state import BoxState
from src.domain.region_boxes import RegionBoxWriteError, box_seq_floor
from src.domain.results import DetectionResult, ItemInputs, ItemRow, MachineBox
from src.routers.curation import regions_boxes_edit, regions_edit
from src.services.curation import region_writes
from src.services.curation.region_box_edits import (
    RegionRevisionConflictError,
    batch_state_builder,
    box_seq_of,
    patch_builder,
    put_builder,
    reason_builder,
    status_builder,
)
from src.services.record.human import ActResult, OneResult
from tests._fake_args import payload_as


BASE = '/curation/projects/default'
AT = datetime(2026, 1, 2, tzinfo=UTC)


def _box(
    box_id: str, bbox: tuple[float, float, float, float], state: str = 'proposed', **kw: Any
) -> BoxState:
    return BoxState(box_id=box_id, bbox=bbox, state=state, ordinal=0, **kw)


def _kinds(act: Any) -> list[ClaimKind]:
    return [c.kind for c in act.claims]


def _claims(drafts: list[ClaimDraft], first_id: int = 1) -> list[Claim]:
    return [commit(d, claim_id=first_id + i, at=AT) for i, d in enumerate(drafts)]


def test_a_new_box_is_one_created_claim_with_the_next_free_id() -> None:
    item = seen(boxes=[_box('b3', (0.2, 0.2, 0.4, 0.4))], region_seen_seq=2)
    act = put_builder(
        [{'box_id': 'b3'}, {'bbox_norm': (0.5, 0.5, 0.7, 0.7)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op',
    )(item)
    created = [c for c in act.claims if c.kind is ClaimKind.BOX_CREATED]
    assert [c.subject.box_id for c in created] == ['b4']
    assert payload_as(BoxCreated, created[0].payload).region_seq == 2


def test_an_id_the_log_ever_named_is_never_minted_again() -> None:
    first = put_builder(
        [{'bbox_norm': (0.2, 0.2, 0.4, 0.4)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op-1',
    )(seen())
    claims = _claims(list(first.claims))
    assert [c.subject.box_id for c in claims if c.kind is ClaimKind.BOX_CREATED] == ['b1']
    # the box is deleted again: no box is shown, but the log still names b1
    gone = seen(claims=claims, boxes=[])
    assert box_seq_of(gone) == 1
    again = put_builder(
        [{'bbox_norm': (0.5, 0.5, 0.7, 0.7)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op-2',
    )(gone)
    assert [c.subject.box_id for c in again.claims if c.kind is ClaimKind.BOX_CREATED] == ['b2']


@pytest.mark.parametrize(('item_box_seq', 'next_id'), [(0, 'b2'), (3, 'b4')])
def test_a_person_and_the_worker_mint_the_same_next_box_id(item_box_seq: int, next_id: str) -> None:
    """A person's edit does not write ``items.box_seq``; both writers mint above the one floor of the
    sequence and the claim log, so a worker re-run never takes an id a person's box holds."""
    first = put_builder(
        [{'bbox_norm': (0.2, 0.2, 0.4, 0.4)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op-1',
    )(seen())
    shown = seen(claims=_claims(list(first.claims)), boxes=[])
    item = replace(shown.inputs.item, box_seq=item_box_seq)
    gone = replace(shown, inputs=replace(shown.inputs, item=item))
    person = put_builder(
        [{'bbox_norm': (0.5, 0.5, 0.7, 0.7)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op-2',
    )(gone)
    (made,) = [c for c in person.claims if c.kind is ClaimKind.BOX_CREATED]
    floor = box_seq_floor(item_box_seq, gone.inputs.claims)
    worker = plan_box_ids({}, {}, [(0.5, 0.5, 0.7, 0.7)], box_seq=floor)
    assert worker.ids == (made.subject.box_id,) == (next_id,)
    assert box_seq_of(gone) == floor


def test_a_moved_box_is_a_moved_claim_and_a_closed_set_states_every_box() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'accepted')])
    act = put_builder(
        [{'box_id': 'b1', 'bbox_norm': (0.25, 0.25, 0.45, 0.45)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op',
    )(item)
    assert _kinds(act) == [ClaimKind.BOX_MOVED, ClaimKind.BOX_STATE_SET]


def test_a_box_outside_the_image_is_refused_before_a_claim_is_built() -> None:
    with pytest.raises(RegionBoxWriteError, match='out of'):
        put_builder(
            [{'bbox_norm': (0.2, 0.2, 1.4, 0.7)}],
            frame='source',
            whole_set_status=None,
            expected_revision=None,
            op_id='op',
        )(seen())


def test_a_box_in_the_parent_frame_is_projected_through_the_item_box() -> None:
    item = seen()  # the item box is (0.1, 0.1, 0.9, 0.9)
    act = put_builder(
        [{'bbox_norm': (0.0, 0.0, 0.5, 0.5)}],
        frame='parent',
        whole_set_status=None,
        expected_revision=None,
        op_id='op',
    )(item)
    created = next(c for c in act.claims if c.kind is ClaimKind.BOX_CREATED)
    assert payload_as(BoxCreated, created.payload).bbox == pytest.approx((0.1, 0.1, 0.5, 0.5))


def test_a_box_in_the_source_frame_is_kept_as_drawn() -> None:
    act = put_builder(
        [{'bbox_norm': (0.3, 0.5, 0.4, 0.6)}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='op',
    )(seen(bbox=(0.2, 0.4, 0.6, 0.8)))
    created = next(c for c in act.claims if c.kind is ClaimKind.BOX_CREATED)
    assert payload_as(BoxCreated, created.payload).bbox == (0.3, 0.5, 0.4, 0.6)


def test_the_parent_frame_is_the_item_crop_even_when_the_item_holds_a_region_box() -> None:
    held = _box('b1', (0.9, 0.9, 0.95, 0.95), 'accepted')
    act = put_builder(
        [{'box_id': 'b1'}, {'box_id': None, 'bbox_norm': (0.5, 0.5, 1.0, 1.0)}],
        frame='parent',
        whole_set_status=None,
        expected_revision=None,
        op_id='op',
    )(seen(bbox=(0.2, 0.4, 0.6, 0.8), boxes=[held]))
    created = next(c for c in act.claims if c.kind is ClaimKind.BOX_CREATED)
    assert payload_as(BoxCreated, created.payload).bbox == pytest.approx((0.4, 0.6, 0.6, 0.8))


@pytest.mark.parametrize('expected', [0, 5])
def test_a_stale_revision_refuses_every_box_edit(expected: int) -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4))], region_revision=3, region_seen_seq=0)
    builders = [
        put_builder(
            [], frame='source', whole_set_status=None, expected_revision=expected, op_id='o'
        ),
        patch_builder('b1', state='accepted', text=None, expected_revision=expected, op_id='o'),
        status_builder(
            'false_positive', rejection_reason=None, expected_revision=expected, op_id='o'
        ),
        reason_builder('blurry', expected_revision=expected, op_id='o'),
        batch_state_builder(
            {item.view.crop_id: ['b1']},
            'accepted',
            expected_revisions={item.view.crop_id: expected},
            op_id='o',
        ),
    ]
    for build in builders:
        with pytest.raises(RegionRevisionConflictError) as refused:
            build(item)
        assert refused.value.current == 3


def test_the_current_revision_is_accepted() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4))], region_revision=3)
    act = patch_builder('b1', state='accepted', text=None, expected_revision=3, op_id='o')(item)
    assert _kinds(act)[0] is ClaimKind.BOX_STATE_SET


def test_a_patch_changes_one_box_and_leaves_its_sibling() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4)), _box('b2', (0.5, 0.5, 0.7, 0.7))])
    act = patch_builder('b1', state='accepted', text=None, expected_revision=None, op_id='o')(item)
    assert {c.subject.box_id for c in act.claims} == {'b1'}


def test_a_patch_of_an_unknown_box_is_a_422_rule() -> None:
    with pytest.raises(RegionBoxWriteError, match='unknown box_id'):
        patch_builder('b9', state='accepted', text=None, expected_revision=None, op_id='o')(seen())


def test_a_typed_text_is_a_text_claim() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'accepted')])
    act = patch_builder('b1', state=None, text='ABC123', expected_revision=None, op_id='o')(item)
    text = next(c for c in act.claims if c.kind is ClaimKind.BOX_TEXT_SET)
    assert payload_as(BoxTextSet, text.payload).text == 'ABC123'


def test_a_batch_state_flips_only_the_named_boxes_and_refuses_an_unknown_one() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4)), _box('b2', (0.5, 0.5, 0.7, 0.7))])
    crop = item.view.crop_id
    act = batch_state_builder({crop: ['b2']}, 'rejected', expected_revisions={}, op_id='o')(item)
    states = [c for c in act.claims if c.kind is ClaimKind.BOX_STATE_SET]
    assert [(c.subject.box_id, payload_as(BoxStateSet, c.payload).state) for c in states] == [
        ('b2', 'rejected')
    ]
    with pytest.raises(RegionBoxWriteError, match='unknown box_id'):
        batch_state_builder({crop: ['b9']}, 'rejected', expected_revisions={}, op_id='o')(item)


def test_no_region_visible_deletes_every_box_and_records_the_verdict() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4)), _box('b2', (0.5, 0.5, 0.7, 0.7))])
    act = status_builder(
        'no_region_visible', rejection_reason=None, expected_revision=None, op_id='o'
    )(item)
    assert _kinds(act).count(ClaimKind.BOX_DELETED) == 2
    assert _kinds(act)[-1] is ClaimKind.REGION_STATUS_SET


def test_confirming_with_no_box_is_a_422_rule() -> None:
    with pytest.raises(RegionBoxWriteError, match='no_boxes'):
        status_builder('detected', rejection_reason=None, expected_revision=None, op_id='o')(seen())


def test_a_confirm_states_every_box_so_the_set_is_closed_by_claims() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'proposed')])
    act = status_builder('detected', rejection_reason=None, expected_revision=None, op_id='o')(item)
    assert [payload_as(BoxStateSet, c.payload).state for c in act.claims] == ['accepted']


def test_a_reason_only_patch_rewrites_the_reason_of_rejected_boxes_only() -> None:
    item = seen(
        boxes=[
            _box('b1', (0.2, 0.2, 0.4, 0.4), 'rejected', rejection_reason='human_rejected'),
            _box('b2', (0.5, 0.5, 0.7, 0.7), 'accepted'),
        ]
    )
    act = reason_builder('blurry', expected_revision=None, op_id='o')(item)
    # the set is closed (nothing proposed), so each box is restated; only the rejected one has a reason
    stated = {
        c.subject.box_id: (
            payload_as(BoxStateSet, c.payload).state,
            payload_as(BoxStateSet, c.payload).rejection_reason,
        )
        for c in act.claims
    }
    assert stated == {'b1': ('rejected', 'blurry'), 'b2': ('accepted', None)}


def test_the_persons_box_state_beats_a_later_machine_write() -> None:
    machine = MachineBox('b1', (0.2, 0.2, 0.4, 0.4), 'proposed', region_seq=1)
    base = ItemInputs(
        item=ItemRow(crop_id='c' * 32, photo_key=7, created_at=T0, box_seq=1, region_seq=1),
        frame=1,
        detections=(
            DetectionResult(
                'detector', 'primary', '1', BOX, T0, class_name='car', confidence=0.9, analyser_id=1
            ),
        ),
        boxes=(machine,),
    )
    first = fold_item(base, REGISTRY, SETTINGS)
    assert first is not None
    item = seen(boxes=first.boxes)
    item = replace(item, view=replace(item.view, crop_id=base.item.crop_id))
    act = patch_builder('b1', state='accepted', text=None, expected_revision=None, op_id='o')(item)
    claims = _claims(list(act.claims))
    # the region stage runs again and proposes the box once more, and finds it rejected this time
    rerun = replace(
        base,
        item=replace(base.item, region_seq=2),
        boxes=(replace(machine, state='rejected', region_seq=2, rejection_reason='verifier'),),
        claims=tuple(claims),
    )
    folded = fold_item(rerun, REGISTRY, SETTINGS)
    assert folded is not None
    assert [(b.box_id, b.state) for b in folded.boxes] == [('b1', 'accepted')]


# --- the routes: what they send to the service, how its refusals answer ----------------------


class _Spy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def one(self, crop_id: str, **kw: Any) -> region_writes.OneWrite:
        self.calls.append({'crop_id': crop_id, **kw})
        return region_writes.OneWrite({'crop_id': crop_id}, {'embedded': 1, 'pending': 0})

    async def batch(self, crop_ids: list[str], **kw: Any) -> region_writes.BatchWrite:
        self.calls.append({'crop_ids': list(crop_ids), **kw})
        return region_writes.BatchWrite(updated=len(crop_ids))


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    spy = _Spy()
    for module in (regions_boxes_edit, regions_edit):
        monkeypatch.setattr(module, 'write_one', spy.one)
        monkeypatch.setattr(module, 'write_batch', spy.batch)
    return spy


@pytest.fixture
def client(spy: _Spy, reference_region_profile: Any) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    return TestClient(app)


def test_put_regions_answers_the_service_item(client: TestClient, spy: _Spy) -> None:
    resp = client.put(
        f'{BASE}/crops/c1/regions',
        json={'boxes': [{'bbox_norm': [0.2, 0.2, 0.4, 0.4]}], 'expected_region_revision': 4},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        'crop_id': 'c1',
        'item': {'crop_id': 'c1'},
        'vector_refresh': {'embedded': 1, 'pending': 0},
    }
    assert spy.calls[0]['kind'] == 'region_edit'


def test_put_regions_refuses_a_contradictory_verdict_before_writing(
    client: TestClient, spy: _Spy
) -> None:
    resp = client.put(
        f'{BASE}/crops/c1/regions',
        json={'boxes': [{'bbox_norm': [0.2, 0.2, 0.4, 0.4]}], 'region_status': 'no_region_visible'},
    )
    assert resp.status_code == 422
    assert spy.calls == []


def test_an_unknown_frame_is_a_422_before_anything_is_written(
    client: TestClient, spy: _Spy
) -> None:
    resp = client.put(
        f'{BASE}/crops/c1/regions',
        json={'boxes': [{'bbox_norm': [0.1, 0.1, 0.5, 0.5]}], 'frame': 'crop'},
    )
    assert resp.status_code == 422
    assert spy.calls == []


def test_a_batch_put_with_a_stored_box_id_is_refused(client: TestClient, spy: _Spy) -> None:
    resp = client.put(
        f'{BASE}/crops/batch_regions', json={'crop_ids': ['c1'], 'boxes': [{'box_id': 'b1'}]}
    )
    assert resp.status_code == 422
    assert spy.calls == []


def test_an_empty_batch_writes_nothing_and_answers_zero_counts(
    client: TestClient, spy: _Spy
) -> None:
    resp = client.post(f'{BASE}/regions/batch_box_state', json={'targets': [], 'state': 'accepted'})
    assert resp.json() == {
        'updated': 0,
        'conflicts': [],
        'invalid': [],
        'items': [],
        'vector_refresh': {'embedded': 0, 'pending': 0},
    }
    assert spy.calls == []


def test_a_batch_box_state_groups_the_targets_by_item(client: TestClient, spy: _Spy) -> None:
    client.post(
        f'{BASE}/regions/batch_box_state',
        json={
            'targets': [
                {'crop_id': 'c1', 'box_id': 'b1'},
                {'crop_id': 'c1', 'box_id': 'b2'},
                {'crop_id': 'c2', 'box_id': 'b1'},
            ],
            'state': 'accepted',
        },
    )
    assert spy.calls[0]['crop_ids'] == ['c1', 'c2']
    assert spy.calls[0]['box_ids_by_crop'] == {'c1': ['b1', 'b2'], 'c2': ['b1']}


def test_a_patch_needs_a_state_or_a_text(client: TestClient, spy: _Spy) -> None:
    assert client.patch(f'{BASE}/crops/c1/regions/b1', json={}).status_code == 400
    assert spy.calls == []


def test_region_meta_with_a_status_is_a_verdict_and_names_the_fields(
    client: TestClient, spy: _Spy
) -> None:
    resp = client.patch(f'{BASE}/crops/c1/region_meta', json={'region_status': 'false_positive'})
    assert resp.status_code == 200
    assert resp.json()['updated_fields'] == ['region_status']
    assert spy.calls[0]['kind'] == 'region_verdict'


def test_region_meta_with_nothing_to_write_is_a_400(client: TestClient, spy: _Spy) -> None:
    assert client.patch(f'{BASE}/crops/c1/region_meta', json={}).status_code == 400


# --- the service: how a refusal of the act is answered --------------------------------------


@pytest.fixture
def item_now(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    item = {
        'crop_id': 'c1',
        'region_revision': 7,
        'region_boxes': [{'box_id': 'b1'}, {'box_id': 'b4'}],
    }

    async def by_id(_crop_id: str) -> dict[str, Any]:
        return item

    monkeypatch.setattr(region_writes, 'item_by_id', by_id)
    monkeypatch.setattr(region_writes, 'current_project_id', lambda: 'p')

    async def no_refresh(_ids: Any) -> dict[str, int]:
        return {'embedded': 0, 'pending': 0}

    monkeypatch.setattr(region_writes, 'refresh_box_embeddings', no_refresh)
    return item


async def _write(make: Any = lambda _op: None) -> Any:
    return await region_writes.write_one(
        'c1', kind='region_edit', writer='human:x', params={}, make=make
    )


@pytest.mark.asyncio
async def test_a_stale_revision_answers_409_with_the_current_item(
    monkeypatch: pytest.MonkeyPatch, item_now: dict[str, Any]
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> OneResult:
        raise RegionRevisionConflictError('c1', 7)

    monkeypatch.setattr(region_writes, 'run_one', refuse)
    with pytest.raises(RequestRejectedError) as raised:
        await _write()
    assert raised.value.status_code == 409
    assert raised.value.detail == {
        'error': 'region_conflict',
        'current_region_revision': 7,
        'current_box_ids': ['b1', 'b4'],
        'item': item_now,
    }


@pytest.mark.asyncio
async def test_an_edit_the_box_rules_refuse_answers_422(
    monkeypatch: pytest.MonkeyPatch, item_now: dict[str, Any]
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> OneResult:
        raise RegionBoxWriteError('no_boxes')

    monkeypatch.setattr(region_writes, 'run_one', refuse)
    with pytest.raises(RequestRejectedError) as raised:
        await _write()
    assert (raised.value.status_code, raised.value.detail) == (422, 'no_boxes')


@pytest.mark.asyncio
async def test_a_missing_item_answers_404_and_an_unchanged_one_answers_the_item(
    monkeypatch: pytest.MonkeyPatch, item_now: dict[str, Any]
) -> None:
    async def run(status: str) -> OneResult:
        return OneResult(None, status)

    async def missing(*_a: Any, **_k: Any) -> OneResult:
        return await run('missing')

    async def skipped(*_a: Any, **_k: Any) -> OneResult:
        return await run('skipped')

    monkeypatch.setattr(region_writes, 'run_one', missing)
    with pytest.raises(RequestRejectedError) as raised:
        await _write()
    assert raised.value.status_code == 404
    monkeypatch.setattr(region_writes, 'run_one', skipped)
    assert (await _write()).item == item_now


def test_a_box_id_named_twice_is_refused() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4))])
    with pytest.raises(RegionBoxWriteError, match='duplicate_box_id'):
        put_builder(
            [{'box_id': 'b1'}, {'box_id': 'b1'}],
            frame='source',
            whole_set_status=None,
            expected_revision=None,
            op_id='o',
        )(item)


def test_a_new_box_needs_a_bbox() -> None:
    with pytest.raises(RegionBoxWriteError, match='bbox_required'):
        put_builder(
            [{'state': 'accepted'}],
            frame='source',
            whole_set_status=None,
            expected_revision=None,
            op_id='o',
        )(seen())


def test_a_box_within_float_noise_of_the_shown_one_is_a_confirmation_not_a_move() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'proposed', score=0.8)])
    act = put_builder(
        [{'box_id': 'b1', 'bbox_norm': (0.2 + 1e-6, 0.2, 0.4, 0.4 - 1e-6), 'state': 'accepted'}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='o',
    )(item)
    assert ClaimKind.BOX_MOVED not in _kinds(act)
    assert [payload_as(BoxStateSet, c.payload).state for c in act.claims] == ['accepted']


def test_accepting_a_false_positive_box_is_one_state_claim() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'false_positive')])
    act = patch_builder('b1', state='accepted', text=None, expected_revision=None, op_id='o')(item)
    assert [(c.subject.box_id, payload_as(BoxStateSet, c.payload).state) for c in act.claims] == [
        ('b1', 'accepted')
    ]


@pytest.mark.asyncio
async def test_a_batch_skips_what_it_refuses_and_reports_each_refusal(
    monkeypatch: pytest.MonkeyPatch, item_now: dict[str, Any]
) -> None:
    good = seen(key=1, boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'proposed')])
    stale = seen(key=2, boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4))], region_revision=9)
    bare = seen(key=3)
    by_id = {item.view.crop_id: item for item in (good, stale, bare)}

    async def run_act(_project: Any, crop_ids: Any, *, build_for: Any, **_kw: Any) -> ActResult:
        build = await build_for(None, 'op')
        written = tuple(c for c in crop_ids if c in by_id and build(by_id[c]).claims)
        return ActResult(uuid.uuid4(), written, (), tuple(c for c in crop_ids if c not in by_id))

    async def items_by_ids(wanted: Any) -> list[dict[str, Any]]:
        return [{**item_now, 'crop_id': c, 'region_revision': 9} for c in wanted]

    monkeypatch.setattr(region_writes, 'run_act', run_act)
    monkeypatch.setattr(region_writes, 'items_by_ids', items_by_ids)
    named = {c: ['b1'] for c in by_id}
    done = await region_writes.write_batch(
        [*by_id, 'gone'],
        kind='region_edit',
        writer='human:x',
        params={},
        make=lambda op: batch_state_builder(
            named,
            'accepted',
            expected_revisions={good.view.crop_id: 0, stale.view.crop_id: 5},
            op_id=op,
        ),
        box_ids_by_crop=named,
    )
    assert done.updated == 1
    assert [r['region_box_id'] for r in done.items] == ['b1']
    assert [i['crop_id'] for i in done.invalid] == [bare.view.crop_id]
    assert {c['crop_id']: c.get('error') for c in done.conflicts} == {
        'gone': None,
        stale.view.crop_id: 'region_conflict',
    }


def test_a_box_left_out_of_the_list_is_deleted() -> None:
    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4)), _box('b2', (0.5, 0.5, 0.7, 0.7))])
    act = put_builder(
        [{'box_id': 'b1'}],
        frame='source',
        whole_set_status=None,
        expected_revision=None,
        op_id='o',
    )(item)
    deleted = [c for c in act.claims if c.kind is ClaimKind.BOX_DELETED]
    assert [c.subject.box_id for c in deleted] == ['b2']


def test_a_person_s_reject_carries_the_human_reason() -> None:
    from src.config.region_rejection import REJECT_REASON_HUMAN

    item = seen(boxes=[_box('b1', (0.2, 0.2, 0.4, 0.4), 'accepted')])
    act = patch_builder('b1', state='rejected', text=None, expected_revision=None, op_id='o')(item)
    assert payload_as(BoxStateSet, act.claims[0].payload).rejection_reason == REJECT_REASON_HUMAN


def test_a_whole_set_confirm_settles_only_the_proposed_boxes() -> None:
    item = seen(
        boxes=[
            _box('b1', (0.2, 0.2, 0.4, 0.4), 'proposed'),
            _box('b2', (0.5, 0.5, 0.7, 0.7), 'false_positive'),
        ]
    )
    act = put_builder(
        [{'box_id': 'b1'}, {'box_id': 'b2'}],
        frame='source',
        whole_set_status='detected',
        expected_revision=None,
        op_id='o',
    )(item)
    states = {c.subject.box_id: payload_as(BoxStateSet, c.payload).state for c in act.claims}
    assert states == {'b1': 'accepted', 'b2': 'false_positive'}


def test_too_many_boxes_in_one_write_is_a_422_before_anything_is_written(
    client: TestClient, spy: _Spy, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def limit() -> int:
        return 1

    monkeypatch.setattr(regions_boxes_edit, 'max_boxes_per_write', limit)
    boxes = [{'bbox_norm': [0.1, 0.1, 0.2, 0.2]}, {'bbox_norm': [0.3, 0.3, 0.4, 0.4]}]
    resp = client.put(f'{BASE}/crops/c1/regions', json={'boxes': boxes})
    assert (resp.status_code, resp.json()['detail']['error']) == (422, 'too_many_boxes')
    assert spy.calls == []


@pytest.mark.parametrize(
    ('method', 'path', 'body'),
    [
        ('put', '/crops/c1/regions', {'boxes': [{'box_id': 'b1', 'state': 'bogus'}]}),
        ('patch', '/crops/c1/regions/b1', {'state': 'bogus'}),
        ('post', '/regions/batch_box_state', {'targets': [], 'state': 'bogus'}),
    ],
)
def test_an_unknown_state_is_a_422_before_anything_is_written(
    client: TestClient, spy: _Spy, method: str, path: str, body: dict[str, Any]
) -> None:
    assert getattr(client, method)(f'{BASE}{path}', json=body).status_code == 422
    assert spy.calls == []
