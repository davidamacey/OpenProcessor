"""`PATCH /crops/{id}/geometry` and `POST /crops/{id}/geometry/undo` on claims.

The builders are tested on the rule they run (an item as the act sees it, ``seen_fakes``); the
transaction around them (two editors with one revision, the operation row rolled back on a refusal,
the ranks of the photo) is ``tests/db/test_label_writes.py`` and ``tests/db/test_geometry_writes.py``,
pending the wave run.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from curation.derived_fakes import IMAGE_ID, PROJECT_KEY
from curation.seen_fakes import seen
from src.clients import photo_path, photo_path_errors
from src.domain import derived_keys
from src.domain.claim_builders_region import put_regions
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import GeometrySet
from src.domain.claims import Claim, ClaimDraft, commit
from src.domain.fold_state import BoxState
from src.domain.region_boxes import RegionBox
from src.domain.region_edit_rules import BoxEdit
from src.services.curation import item_geometry as geometry_service
from src.services.curation.item_geometry import (
    GeometryConflictError,
    NoGeometryToUndoError,
    RegionsChangedError,
    RegionsOutsideItemError,
    edit_builder,
    undo_builder,
)
from tests._fake_args import payload_as


BASE = '/curation/projects/default'
ORIGINAL = (0.1, 0.1, 0.9, 0.9)
MOVED = (0.15, 0.15, 0.8, 0.8)
AT = datetime(2026, 1, 2, tzinfo=UTC)


def _claims(drafts: list[ClaimDraft], first_id: int) -> list[Claim]:
    return [commit(d, claim_id=first_id + i, at=AT) for i, d in enumerate(drafts)]


def _region(box_id: str, bbox: tuple[float, float, float, float]) -> BoxState:
    return BoxState(box_id=box_id, bbox=bbox, state='accepted', ordinal=1)


def test_a_move_writes_one_geometry_claim_with_the_box_and_the_machine_box() -> None:
    act = edit_builder(MOVED, expected_revision=0, drop_region_box_ids=[], op_id='op-1')(seen())
    [claim] = act.claims
    assert claim.kind is ClaimKind.GEOMETRY_SET
    assert payload_as(GeometrySet, claim.payload).bbox == MOVED
    assert claim.subject.machine_bbox == ORIGINAL


def test_a_stale_revision_refuses_the_move_and_the_undo() -> None:
    item = seen(geometry_revision=2)
    with pytest.raises(GeometryConflictError):
        edit_builder(MOVED, expected_revision=1, drop_region_box_ids=[], op_id='op')(item)
    with pytest.raises(GeometryConflictError):
        undo_builder(expected_revision=1, op_id='op')(item)


def test_regions_outside_the_new_box_are_refused_unless_listed_and_then_deleted() -> None:
    inside, outside = _region('b1', (0.15, 0.15, 0.3, 0.3)), _region('b2', (0.4, 0.4, 0.5, 0.5))
    item = seen(boxes=[inside, outside])
    shrink = (0.1, 0.1, 0.35, 0.35)
    with pytest.raises(RegionsOutsideItemError) as refused:
        edit_builder(shrink, expected_revision=0, drop_region_box_ids=[], op_id='op')(item)
    assert refused.value.box_ids == ['b2']

    act = edit_builder(shrink, expected_revision=0, drop_region_box_ids=['b2'], op_id='op')(item)
    assert [c.kind for c in act.claims] == [ClaimKind.GEOMETRY_SET, ClaimKind.BOX_DELETED]
    assert act.claims[1].subject.box_id == 'b2'


def _after_a_move(*, drop: bool) -> tuple[Any, list[Claim]]:
    boxes = [_region('b2', (0.4, 0.4, 0.5, 0.5))] if drop else []
    shrink = (0.1, 0.1, 0.35, 0.35) if drop else MOVED
    act = edit_builder(
        shrink, expected_revision=0, drop_region_box_ids=['b2'] if drop else [], op_id='op-move'
    )(seen(boxes=boxes))
    return act, _claims(list(act.claims), 10)


def test_an_undo_withdraws_the_whole_move_including_the_boxes_it_dropped() -> None:
    _, claims = _after_a_move(drop=True)
    act = undo_builder(expected_revision=1, op_id='op-undo')(
        seen(claims=claims, geometry_revision=1)
    )
    assert {c.withdraws_claim_id for c in act.claims} == {10, 11}
    assert {c.op_id for c in act.claims} == {'op-undo'}


def test_an_undo_with_no_move_on_record_has_nothing_to_undo() -> None:
    with pytest.raises(NoGeometryToUndoError):
        undo_builder(expected_revision=0, op_id='op')(seen())


def test_an_undo_after_a_region_edit_that_followed_a_drop_is_refused() -> None:
    _, claims = _after_a_move(drop=True)
    edit = put_regions(
        seen(claims=claims).view,
        [RegionBox('b1', (0.15, 0.15, 0.3, 0.3), 'proposed')],
        [BoxEdit('b1', state='accepted')],
        box_seq=1,
        region_seq=0,
        op_id='op-region',
    )
    claims += _claims(edit.drafts, 20)
    with pytest.raises(RegionsChangedError):
        undo_builder(expected_revision=1, op_id='op')(seen(claims=claims, geometry_revision=1))


def test_an_undo_of_a_move_that_dropped_nothing_leaves_later_region_edits_alone() -> None:
    _, claims = _after_a_move(drop=False)
    edit = put_regions(
        seen(claims=claims).view,
        [RegionBox('b1', (0.2, 0.2, 0.3, 0.3), 'proposed')],
        [BoxEdit('b1', state='accepted')],
        box_seq=1,
        region_seq=0,
        op_id='op-region',
    )
    claims += _claims(edit.drafts, 20)
    act = undo_builder(expected_revision=1, op_id='op')(seen(claims=claims, geometry_revision=1))
    assert {c.withdraws_claim_id for c in act.claims} == {10}


@pytest.fixture
def client() -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    return TestClient(app)


@pytest.mark.parametrize(
    ('bbox', 'code'),
    [
        ([0.2, 0.2, 1.4, 0.7], 'box_out_of_image'),
        ([0.5, 0.2, 0.2, 0.7], 'degenerate_box'),
        ([0.2, 0.2, 0.201, 0.7], 'box_too_small'),
    ],
)
def test_box_refusals_apply_to_a_move_before_anything_is_written(
    client: TestClient, bbox: list[float], code: str
) -> None:
    resp = client.patch(
        f'{BASE}/crops/it-1/geometry', json={'bbox_norm': bbox, 'expected_geometry_revision': 0}
    )
    assert (resp.status_code, resp.json()['detail']['error']) == (422, code)


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    mock.forget_derived = AsyncMock()
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: mock)
    monkeypatch.setattr(geometry_service, 'current_project_key', lambda: PROJECT_KEY)
    return mock


def _name(box: tuple[float, ...]) -> str:
    return derived_keys.box_id(box)


@pytest.mark.asyncio
async def test_a_move_erases_the_plain_crop_file_of_the_old_box(front: MagicMock) -> None:
    await geometry_service._forget_old_crop(IMAGE_ID, ORIGINAL, MOVED)
    front.forget_derived.assert_awaited_once_with(PROJECT_KEY, boxes={IMAGE_ID: [_name(ORIGINAL)]})


@pytest.mark.asyncio
async def test_a_move_to_the_same_box_erases_nothing(front: MagicMock) -> None:
    await geometry_service._forget_old_crop(IMAGE_ID, ORIGINAL, ORIGINAL)
    front.forget_derived.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_erase_leaves_the_edit_standing(
    front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    front.forget_derived.side_effect = photo_path_errors.PhotoPathUnavailableError('front is down')
    before = {'image_id': IMAGE_ID, 'bbox_norm': ORIGINAL, 'geometry_revision': 0}
    after = {'image_id': IMAGE_ID, 'bbox_norm': MOVED, 'geometry_revision': 1}
    reads = iter([before, after])
    written_calls: list[str] = []

    async def item_by_id(_crop_id: str) -> dict[str, Any]:
        return next(reads)

    async def run_one(*_args: Any, **kwargs: Any) -> Any:
        written_calls.append(kwargs['kind'])
        return MagicMock(status='written')

    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(geometry_service, 'current_project_id', lambda: 'p-1')
    monkeypatch.setattr(geometry_service, 'item_by_id', item_by_id)
    monkeypatch.setattr(geometry_service, 'run_one', run_one)
    monkeypatch.setattr(geometry_service, 'async_session_factory', lambda: lambda: session)
    monkeypatch.setattr(
        geometry_service, 'written_image', AsyncMock(return_value=(['box-view'], 'counts'))
    )
    monkeypatch.setattr(geometry_service, 'embed_item_inline', AsyncMock(return_value='embedded'))

    with capture_logs() as logs:
        result = await geometry_service.edit_geometry(
            'it-1', bbox=MOVED, expected_revision=0, drop_region_box_ids=[]
        )

    assert written_calls == ['geometry']
    assert result.item == after
    assert result.item['bbox_norm'] == MOVED
    front.forget_derived.assert_awaited_once()
    assert [e['event'] for e in logs if e['log_level'] == 'warning'] == ['forget_derived_failed']
