"""Region-status invariants are enforced by the backend, not the client.

Every human region writer (``PUT /crops/{id}/regions``, ``PUT
/crops/batch_regions``, ``PATCH /crops/{id}/region_meta``, ``POST
/regions/batch_status``) must leave the stored region self-consistent:

- a status whose lifecycle entry says ``clears_box`` (``no_region_visible``)
  empties the box list, whichever writer set it (an empty list written by
  ``PUT regions`` is that same status);
- ``region_verified`` is derived from the status (``detected`` -> true,
  anything else -> false), never taken from the request;
- ``detected`` without a box is refused;
- each writer returns the post-write item(s) in the shared wire format.

``GET /regions/statuses`` serves the lifecycle vocabulary those rules
come from.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.test_regions_router import _FakeRegionOS
from src.config import get_region_fields
from src.config.region_state import RegionStatus
from src.routers.curation._crop_write_models import HUMAN_REGION_STATUS_VALUES
from src.services.curation.wire import ITEM_WIRE_KEYS, REGION_ROW_EXTRA_KEYS, SERVER_PATH_KEYS


# No-profile gating contract: this file exercises region routes, which
# require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


F = get_region_fields()
BOX = [0.1, 0.2, 0.3, 0.4]


def _boxed(crop_id: str) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'bbox_norm': [0.0, 0.0, 0.5, 0.5],
        # PATCH region_meta / POST batch_status now operate on
        # region_boxes (boxes_with_status), not the retired item-level
        # region_bbox_norm/region_score scalars -- an accepted box is what
        # a DETECTED item actually carries under the box-list model.
        F.boxes: [{'box_id': 'b1', 'bbox_norm': list(BOX), 'state': 'accepted', 'score': 0.91}],
        F.status: RegionStatus.DETECTED.value,
        F.verified: True,
    }


def _box_states(doc: dict[str, Any]) -> list[str]:
    return [b['state'] for b in doc.get(F.boxes) or []]


@pytest.fixture
def fake_os() -> _FakeRegionOS:
    return _FakeRegionOS(
        {
            'boxed-1': _boxed('boxed-1'),
            'boxed-2': _boxed('boxed-2'),
            'empty-1': {'crop_id': 'empty-1', F.status: 'pending_detection'},
        }
    )


@pytest.fixture
def client(fake_os: _FakeRegionOS) -> Any:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------- box clearing


def test_batch_status_no_region_visible_clears_box(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    resp = client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': ['boxed-1', 'boxed-2'], 'region_status': 'no_region_visible'},
    )
    assert resp.status_code == 200, resp.text
    for cid in ('boxed-1', 'boxed-2'):
        doc = fake_os._docs[cid]
        assert doc[F.boxes] == []
        assert doc[F.verified] is False


def test_patch_meta_no_region_visible_clears_box(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta',
        json={'region_status': 'no_region_visible'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert doc[F.boxes] == []
    assert doc[F.verified] is False


def test_false_positive_keeps_box(client: TestClient, fake_os: _FakeRegionOS) -> None:
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta',
        json={'region_status': 'false_positive'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert _box_states(doc) == ['false_positive']
    assert doc[F.boxes][0]['bbox_norm'] == BOX
    assert doc[F.verified] is False


# ------------------------------------------------------- M1: rejection reason


def test_patch_meta_no_region_visible_with_reason_persists_it(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    """The main Reject action (`no_region_visible`) with
    a reason used to drop the reason entirely -- `boxes_with_status`
    returns `[]` for it, so no box could carry it, and the mirror was set
    to `None` unconditionally."""
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta',
        json={'region_status': 'no_region_visible', 'region_rejection_reason': 'glare'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert doc[F.boxes] == []
    assert doc[F.rejection_reason] == 'glare'
    assert resp.json()['item']['region_rejection_reason'] == 'glare'


def test_patch_meta_reason_only_updates_the_item_level_mirror(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    """A reason-only PATCH (no status change) used to
    patch the box's `rejection_reason` but never the item-level mirror
    the labeler reads as authoritative -- the operator saw the stale
    reason right after changing it."""
    fake_os._docs['rejected-1'] = {
        'crop_id': 'rejected-1',
        F.status: RegionStatus.VERIFY_REJECTED.value,
        F.boxes: [
            {
                'box_id': 'b1',
                'bbox_norm': list(BOX),
                'state': 'rejected',
                'score': 0.5,
                'rejection_reason': 'region_visible_elsewhere',
            }
        ],
        F.rejection_reason: 'region_visible_elsewhere',
    }
    fake_os._seq['rejected-1'] = 0
    resp = client.patch(
        '/curation/projects/default/crops/rejected-1/region_meta',
        json={'region_rejection_reason': 'blurry'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['rejected-1']
    assert doc[F.boxes][0]['rejection_reason'] == 'blurry'
    assert doc[F.rejection_reason] == 'blurry'
    assert resp.json()['item']['region_rejection_reason'] == 'blurry'


def test_patch_meta_reason_only_on_box_less_item_updates_not_wipes_the_reason(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    """A reason-only PATCH on a box-less
    `no_region_visible` item (the Reject-with-reason case) must update the stored
    reason, not erase it -- `boxes_write_fields([])` always re-derives
    `rejection_reason=None` from an empty box list."""
    fake_os._docs['no-region-1'] = {
        'crop_id': 'no-region-1',
        F.status: RegionStatus.NO_REGION_VISIBLE.value,
        F.boxes: [],
        F.rejection_reason: 'X',
    }
    fake_os._seq['no-region-1'] = 0
    resp = client.patch(
        '/curation/projects/default/crops/no-region-1/region_meta',
        json={'region_rejection_reason': 'Y'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['no-region-1']
    assert doc[F.rejection_reason] == 'Y'
    assert resp.json()['item']['region_rejection_reason'] == 'Y'


def test_patch_meta_reason_only_on_accepted_only_item_does_not_store_reason(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    """A reason-only PATCH on an item with no
    rejected box (e.g. an accepted-only `detected` item) must not store or
    serve a `region_rejection_reason` -- `reason_only_box_write`'s original
    condition (`not any(rejected box)`) was true for any non-rejected
    item, not just a box-less one, which brought back an item-level reason on accepted-only items."""
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta',
        json={'region_rejection_reason': 'Y'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert doc[F.rejection_reason] is None
    assert resp.json()['item']['region_rejection_reason'] is None


# ------------------------------------------------------------- M2: the mirror


_RETIRED_ITEM_KEYS = frozenset({'region_bbox_norm', 'region_score', 'region_detector'})


def test_verify_rejected_keeps_the_box_in_the_list_and_writes_no_item_mirror(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    """A human `verify_rejected` leaves the box in the list as `rejected`;
    nothing on the item describes it as a region (an accepted-region
    mirror would make a rejected box look accepted to every reader)."""
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta',
        json={'region_status': 'verify_rejected'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert _box_states(doc) == ['rejected']
    assert doc[F.count] == 0
    assert doc[F.rejected_count] == 1
    assert not _RETIRED_ITEM_KEYS & set(doc)


def test_item_summary_follows_the_box_list(client: TestClient, fake_os: _FakeRegionOS) -> None:
    """Accepting a second box moves the item's count and max score with the
    list, and no per-box scalar is mirrored onto the item."""
    fake_os._docs['multi-1'] = {
        'crop_id': 'multi-1',
        F.status: RegionStatus.DETECTED.value,
        F.boxes: [
            {'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.2, 0.2], 'state': 'accepted', 'score': 0.5},
            {'box_id': 'b2', 'bbox_norm': [0.3, 0.3, 0.4, 0.4], 'state': 'proposed', 'score': 0.95},
        ],
    }
    fake_os._seq['multi-1'] = 0
    resp = client.patch(
        '/curation/projects/default/crops/multi-1/regions/b2',
        json={'state': 'accepted'},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['multi-1']
    assert doc[F.count] == 2
    assert doc[F.max_score] == 0.95
    assert not _RETIRED_ITEM_KEYS & set(doc)


# ------------------------------------------------------------ derived verified


def test_batch_status_detected_derives_verified_ignoring_client_value(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    fake_os._docs['boxed-1'][F.verified] = False
    resp = client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': ['boxed-1'], 'region_status': 'detected', 'region_verified': False},
    )
    assert resp.status_code == 200, resp.text
    assert fake_os._docs['boxed-1'][F.verified] is True


def test_batch_status_rejection_unsets_verified(client: TestClient, fake_os: _FakeRegionOS) -> None:
    resp = client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': ['boxed-1'], 'region_status': 'verify_rejected', 'region_verified': True},
    )
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert doc[F.verified] is False
    assert _box_states(doc) == ['rejected']
    assert doc[F.boxes][0]['bbox_norm'] == BOX


def test_patch_meta_detected_sets_verified(client: TestClient, fake_os: _FakeRegionOS) -> None:
    fake_os._docs['boxed-1'][F.verified] = False
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta', json={'region_status': 'detected'}
    )
    assert resp.status_code == 200, resp.text
    assert fake_os._docs['boxed-1'][F.verified] is True


def test_patch_meta_detected_without_box_is_refused(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    resp = client.patch(
        '/curation/projects/default/crops/empty-1/region_meta', json={'region_status': 'detected'}
    )
    assert resp.status_code == 422, resp.text
    assert fake_os._docs['empty-1'][F.status] == 'pending_detection'


def test_batch_status_detected_without_box_is_reported_invalid(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    resp = client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': ['boxed-1', 'empty-1'], 'region_status': 'detected'},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['updated'] == 1
    assert [i['crop_id'] for i in body['invalid']] == ['empty-1']
    assert fake_os._docs['empty-1'][F.status] == 'pending_detection'


# ------------------------------------------------------------ post-write items


def test_patch_meta_returns_post_write_item(client: TestClient) -> None:
    resp = client.patch(
        '/curation/projects/default/crops/boxed-1/region_meta',
        json={'region_status': 'no_region_visible'},
    )
    item = resp.json()['item']
    assert set(item) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS
    assert item['region_status'] == 'no_region_visible'
    assert item['region_boxes'] == []
    assert item['region_verified'] is False
    assert item['region_validated'] is True


def test_batch_status_returns_post_write_items(client: TestClient) -> None:
    resp = client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': ['boxed-1', 'boxed-2'], 'region_status': 'false_positive'},
    )
    items = resp.json()['items']
    assert [i['crop_id'] for i in items] == ['boxed-1', 'boxed-2']
    # Whole-set writes are item-level rows: the item plus `region_box_id: null`.
    assert all(set(i) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS | REGION_ROW_EXTRA_KEYS for i in items)
    assert all(i['region_box_id'] is None for i in items)
    assert all(i['region_status'] == 'false_positive' for i in items)


def test_put_regions_returns_post_write_item(client: TestClient) -> None:
    resp = client.put(
        '/curation/projects/default/crops/empty-1/regions',
        json={'boxes': [{'box_id': None, 'bbox_norm': BOX}]},
    )
    assert resp.status_code == 200, resp.text
    item = resp.json()['item']
    assert set(item) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS
    assert item['region_status'] == 'detected'
    assert item['region_verified'] is True
    assert item['region_validated'] is True
    (box,) = item['region_boxes']
    assert box['bbox_norm'] == BOX
    assert box['state'] == 'accepted'


def test_put_regions_empty_list_is_no_region_visible_and_unsets_verified(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    resp = client.put('/curation/projects/default/crops/boxed-1/regions', json={'boxes': []})
    assert resp.status_code == 200, resp.text
    doc = fake_os._docs['boxed-1']
    assert doc[F.boxes] == []
    assert doc[F.verified] is False
    assert resp.json()['item']['region_status'] == 'no_region_visible'


def test_put_regions_no_region_visible_status_with_boxes_is_contradictory(
    client: TestClient, fake_os: _FakeRegionOS
) -> None:
    resp = client.put(
        '/curation/projects/default/crops/boxed-1/regions',
        json={'boxes': [{'box_id': 'b1'}], 'region_status': 'no_region_visible'},
    )
    assert resp.status_code == 422, resp.text
    assert _box_states(fake_os._docs['boxed-1']) == ['accepted']


def test_batch_regions_returns_post_write_items(client: TestClient) -> None:
    resp = client.put(
        '/curation/projects/default/crops/batch_regions',
        json={'crop_ids': ['boxed-1', 'boxed-2'], 'boxes': []},
    )
    assert resp.status_code == 200, resp.text
    items = resp.json()['items']
    assert [i['crop_id'] for i in items] == ['boxed-1', 'boxed-2']
    assert all(i['region_boxes'] == [] for i in items)
    assert all(i['region_status'] == 'no_region_visible' for i in items)


# ------------------------------------------------------------- the vocabulary


def test_status_catalog_covers_every_status(client: TestClient) -> None:
    resp = client.get('/curation/projects/default/regions/statuses')
    assert resp.status_code == 200, resp.text
    body = resp.json()
    values = [s['value'] for s in body['statuses']]
    assert values == [s.value for s in RegionStatus]
    writable = {s['value'] for s in body['statuses'] if s['human_writable']}
    assert writable == {s.value for s in HUMAN_REGION_STATUS_VALUES}
    assert body['confirm_status'] == 'detected'
    assert body['reject_status'] == 'no_region_visible'
    assert body['false_positive_status'] == 'false_positive'
    by_value = {s['value']: s for s in body['statuses']}
    assert by_value['no_region_visible']['clears_box'] is True
    assert by_value['false_positive']['clears_box'] is False
    assert by_value['pending_detection']['role'] == 'pending'
    assert by_value['pending_detection']['terminal'] is False
    assert by_value['detected']['role'] == 'positive'
    assert {k for k, v in by_value.items() if v['wants_reason']} == {
        'verify_rejected',
        'no_region_visible',
    }
    for entry in body['statuses']:
        assert set(entry) == {
            'value',
            'label',
            'role',
            'terminal',
            'human_writable',
            'clears_box',
            'wants_reason',
        }
