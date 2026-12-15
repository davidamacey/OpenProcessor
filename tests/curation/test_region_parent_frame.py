"""Region boxes in the item-crop ("parent") frame are converted by the server.

A client draws a region on the item crop. It sends that box to ``PUT
/crops/{id}/regions`` with ``frame='parent'`` and the server projects it
into the source frame through the item's own stored ``bbox_norm`` (not
through any region box). Every served box carries ``bbox_in_parent``, the
stored region re-expressed in the crop frame, so a client never does frame
math in either direction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from curation.seen_fakes import seen
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import BoxCreated
from src.domain.region_boxes import RegionBoxWriteError
from src.services.curation.region_box_edits import put_builder
from tests._fake_args import payload_as


if TYPE_CHECKING:
    from src.services.record.human import Seen


# No-profile gating contract: this file exercises region routes, which
# require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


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
    return tuple(payload_as(BoxCreated, created.payload).bbox)


def test_put_regions_parent_frame_without_a_usable_item_box_is_refused() -> None:
    degenerate = seen(bbox=(0.5, 0.5, 0.5, 0.9))
    with pytest.raises(RegionBoxWriteError, match='degenerate'):
        _created_bbox('parent', (0.1, 0.1, 0.5, 0.5), degenerate)
