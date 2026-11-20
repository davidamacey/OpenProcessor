"""A stored proposed box must survive re-verification, with its untouched rejected sibling.

An item at ``pending_verification`` holds a stored ``proposed`` box (b3) and a rejected sibling (b2).
The worker's Path 1 re-verifies the proposed box through the VLM and writes the result back under the
same box ids: b3 resolved (accepted or rejected), b2 untouched, never a wiped list.

Where the person's own box survives a worker write is the claim fold, not this writer:
``tests/db/test_region_writes.py::test_a_worker_write_keeps_the_persons_box_and_grows_the_revision``
(pending the wave run). The seed used to go through the person's ``PUT /crops/{crop_id}/regions``
route; that route is lane S4b's, so the stored boxes are seeded straight into the record stand-in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import _drive_worker
from src.config import get_region_fields
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_models import VlmCombinedReply


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('reference_region_profile')

F = get_region_fields()

ITEM_BBOX = [0.1, 0.1, 0.9, 0.9]
# In SOURCE frame, inside the item bbox above.
PROPOSED_BBOX = [0.3, 0.6, 0.6, 0.75]
SIBLING_BBOX = [0.15, 0.15, 0.2, 0.2]


def _seed_pending_verification() -> dict[str, Any]:
    """An item at ``pending_verification`` with the stored sibling b2 (rejected) and the stored
    proposed box b3."""
    return {
        'crop_id': 'c1',
        'image_path': '/nonexistent/source.jpg',
        'bbox_norm': ITEM_BBOX,
        F.status: 'pending_verification',
        'class_name': 'sedan',
        'class_source': 'classifier_model',
        'confidence': 0.95,
        'created_at': '2026-09-24T00:00:00+00:00',
        F.boxes: [
            {
                'box_id': 'b2',
                'bbox_norm': SIBLING_BBOX,
                'state': 'rejected',
                'score': 0.4,
                'rejection_reason': 'verifier_no_verdict',
            },
            {'box_id': 'b3', 'bbox_norm': PROPOSED_BBOX, 'state': 'proposed'},
        ],
        F.box_seq: 3,
        F.revision: 1,
    }


class TestPendingVerificationPreservesStoredBoxes:
    @pytest.mark.asyncio
    async def test_proposed_box_survives_reverification_with_sibling_intact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _seed_pending_verification()})
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[
                VlmBoxVerdict(box=1, bbox_correct=True, confidence='high', text_reply='DNV20')
            ],
        )
        await _drive_worker(
            tmp_path, monkeypatch, record=record, primary=None, segmenter=None, reply=reply
        )

        (write,) = record.writes
        boxes_by_id = {b['box_id']: b for b in write.boxes}
        # The proposed box (b3) is still present, resolved by the VLM, never silently dropped.
        assert 'b3' in boxes_by_id, f'box b3 missing from {boxes_by_id}'
        assert boxes_by_id['b3']['state'] == 'accepted'
        assert boxes_by_id['b3']['bbox'] == PROPOSED_BBOX
        # The untouched rejected sibling (b2) is still present too.
        assert 'b2' in boxes_by_id, f'sibling box b2 missing from {boxes_by_id}'
        assert boxes_by_id['b2']['state'] == 'rejected'
        assert boxes_by_id['b2']['bbox'] == SIBLING_BBOX
        # An accepted box exists -> item status is detected.
        assert write.status == 'detected'

    @pytest.mark.asyncio
    async def test_proposed_box_rejected_by_vlm_still_kept_reviewable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A VLM rejection of the re-verified box must still keep it (and its sibling) in the list,
        never wipe the item back to empty."""
        record = RecordStandIn({'c1': _seed_pending_verification()})
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[VlmBoxVerdict(box=1, bbox_correct=False, confidence='high')],
        )
        await _drive_worker(
            tmp_path, monkeypatch, record=record, primary=None, segmenter=None, reply=reply
        )

        (write,) = record.writes
        boxes_by_id = {b['box_id']: b for b in write.boxes}
        assert 'b3' in boxes_by_id
        assert boxes_by_id['b3']['state'] == 'rejected'
        assert 'b2' in boxes_by_id
        assert write.status == 'verify_rejected'
