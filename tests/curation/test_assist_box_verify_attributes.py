"""Assist on boxes: how a run names its boxes and what it refuses. What a chunk sends and writes for
verify and box attributes is tested in ``test_assist_verify_record.py`` and ``test_assist_chunk.py``."""

from __future__ import annotations

from typing import Any

import pytest

from src.config import get_region_fields
from src.domain.region_boxes import RegionBox, boxes_write_fields


pytest_plugins = ['curation.assist_queue']
pytestmark = pytest.mark.db

F = get_region_fields()
RUNS = '/assist/runs'


@pytest.fixture
def world(assist_queue: Any, stack: Any, readable_crops: None, doc_seams: Any) -> Any:
    stack.seams = doc_seams
    return stack


def _box(box_id: str, x: float, **over: Any) -> RegionBox:
    fields: dict[str, Any] = {
        'box_id': box_id,
        'bbox_norm': (x, 0.1, x + 0.1, 0.3),
        'state': 'proposed',
        'score': 0.8,
        'detector': 'det_model',
        'source': 'detector',
    }
    fields.update(over)
    return RegionBox(**fields)


def _seed(stack: Any, crop_id: str, *boxes: RegionBox, **doc: Any) -> None:
    stack.seed(
        crop_id,
        class_source='item_model',
        **{F.status: 'pending_verification'},
        **boxes_write_fields(list(boxes), current_src={}),
        **doc,
    )


def _body(target: dict[str, Any], actions: list[str], **over: Any) -> dict[str, Any]:
    return {'target': target, 'actions': actions, 'dry_run': False, **over}


def _boxes_target(*pairs: tuple[str, str]) -> dict[str, Any]:
    return {'kind': 'boxes', 'boxes': [{'crop_id': c, 'box_id': b} for c, b in pairs]}


def _boxes_target_body(*pairs: tuple[str, str], actions: list[str] | None = None) -> dict[str, Any]:
    return _body(_boxes_target(*pairs), actions or ['verify'])


def test_an_unknown_box_or_crop_is_counted_not_sent(world: Any) -> None:
    _seed(world, 'c1', _box('b1', 0.1))

    r = world.post(RUNS, **_boxes_target_body(('c1', 'nope'), ('ghost', 'b1')) | {'dry_run': True})

    body = r.json()
    assert r.status_code == 200, r.text
    assert body['resolved']['skipped']['box_not_found'] == 1
    assert body['resolved']['skipped']['not_found'] == 1
    assert world.upstream.vlm_requests == []


@pytest.mark.parametrize(
    'body',
    [
        _boxes_target_body(('c1', 'b1'), actions=['classify']),
        _body(_boxes_target(('c1', 'b1')), ['verify'], sample={'mode': 'representative'}),
        _body(
            {'kind': 'cluster', 'cluster_uid': '0c9a9f5e-3b7d-4a6f-8f0e-5d1b2c3d4e5f'}, ['verify']
        ),
        _body({'kind': 'filter', 'filter': {'class_id': 1}}, ['verify']),
    ],
)
def test_requests_that_make_no_sense_are_refused(world: Any, body: dict[str, Any]) -> None:
    r = world.post(RUNS, **body)
    assert (r.status_code, r.json()['detail']['error']) == (422, 'invalid_request')


def test_verify_regions_route_is_gone(world: Any) -> None:
    r = world.client.post(
        '/curation/projects/default/vlm/verify_regions', json={'crop_ids': ['c1']}
    )
    assert r.status_code in (404, 405)
