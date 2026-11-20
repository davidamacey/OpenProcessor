"""Region boxes in the item-crop ("parent") frame are converted by the server.

A client draws a region on the item crop. It sends that box to ``PUT
/crops/{id}/regions`` with ``frame='parent'`` and the server projects it
into the source frame through the item's own stored ``bbox_norm`` (not
through any region box). Every served box carries ``bbox_in_parent``, the
stored region re-expressed in the crop frame, so a client never does frame
math in either direction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _embedding_registry_fake import DEFAULT_STATE_FIELDS

from curation.seen_fakes import seen
from src.config import get_region_fields
from src.domain.claim_kinds import ClaimKind
from src.domain.fold_state import BoxState
from src.domain.region_boxes import RegionBoxWriteError
from src.services.curation.region_box_edits import put_builder
from src.services.curation.wire import serialize_item


if TYPE_CHECKING:
    from src.services.record.human import Seen


# No-profile gating contract: this file exercises region routes, which
# require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


F = get_region_fields()
PARENT = (0.2, 0.4, 0.6, 0.8)  # item box in the source frame


def _created_bbox(frame: str, box: tuple[float, ...], item: Seen) -> tuple[float, ...]:
    act = put_builder(
        [{'box_id': None, 'bbox_norm': box}],
        frame=frame,
        whole_set_status=None,
        expected_revision=None,
        op_id='o',
    )(item)
    (created,) = [c for c in act.claims if c.kind is ClaimKind.BOX_CREATED]
    return tuple(created.payload.bbox)  # type: ignore[attr-defined]


def test_put_regions_parent_frame_is_projected_to_source() -> None:
    bbox = _created_bbox('parent', (0.5, 0.5, 1.0, 1.0), seen(bbox=PARENT))
    assert bbox == pytest.approx((0.4, 0.6, 0.6, 0.8))


def test_put_regions_projects_through_the_item_box_not_a_region_box() -> None:
    """The frame a parent-frame box is drawn in is the *item crop*; an
    item that already holds a (different) region box must not change it."""
    held = BoxState(box_id='b1', bbox=(0.9, 0.9, 0.95, 0.95), state='accepted', ordinal=0)
    act = put_builder(
        [{'box_id': 'b1'}, {'box_id': None, 'bbox_norm': (0.5, 0.5, 1.0, 1.0)}],
        frame='parent',
        whole_set_status=None,
        expected_revision=None,
        op_id='o',
    )(seen(bbox=PARENT, boxes=[held]))
    (created,) = [c for c in act.claims if c.kind is ClaimKind.BOX_CREATED]
    assert created.payload.bbox == pytest.approx((0.4, 0.6, 0.6, 0.8))  # type: ignore[attr-defined]


def test_put_regions_default_frame_is_source() -> None:
    assert _created_bbox('source', (0.3, 0.5, 0.4, 0.6), seen(bbox=PARENT)) == (0.3, 0.5, 0.4, 0.6)


def test_put_regions_parent_frame_without_a_usable_item_box_is_refused() -> None:
    degenerate = seen(bbox=(0.5, 0.5, 0.5, 0.9))
    with pytest.raises(RegionBoxWriteError, match='degenerate'):
        _created_bbox('parent', (0.1, 0.1, 0.5, 0.5), degenerate)


def _wire_box(src_box: list[float], item_box: list[float] | None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        F.boxes: [{'box_id': 'b1', 'bbox_norm': src_box, 'state': 'accepted'}],
    }
    if item_box is not None:
        doc['bbox_norm'] = item_box
    (box,) = serialize_item(doc, 'x', state_fields=DEFAULT_STATE_FIELDS, api_prefix='')[
        'region_boxes'
    ]
    return box


def test_wire_box_bbox_in_parent() -> None:
    box = _wire_box([0.4, 0.6, 0.6, 0.8], list(PARENT))
    assert box['bbox_in_parent'] == pytest.approx([0.5, 0.5, 1.0, 1.0])


@pytest.mark.parametrize(
    'item_box',
    [None, [0.5, 0.5, 0.5, 0.9]],  # no item box; degenerate item box
)
def test_wire_box_bbox_in_parent_null_when_not_derivable(item_box: list[float] | None) -> None:
    assert _wire_box([0.4, 0.6, 0.6, 0.8], item_box)['bbox_in_parent'] is None
