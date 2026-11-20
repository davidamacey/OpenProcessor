"""Regression: a human's proposed box must survive re-verification.

Scenario: a human proposes a box (``PUT /crops/{crop_id}/regions`` with no
``region_status`` leaves ``pending_verification``). The
streaming worker's Path 1 must read that stored ``proposed`` box (never a
single-box scalar, which this item never had), re-verify it through the VLM,
and merge the result back into the item's ``region_boxes`` list WITHOUT
discarding the untouched rejected sibling the human's PUT also carried
forward.

Before the B1 fix: Path 1 fired only on the legacy single-box scalar,
which this item never populated, so the
worker ran the segmenter cold and wrote a brand-new single-box list --
silently destroying both the human's proposed box and its sibling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.region_cascade_helpers import _drive_worker, _FakeOpenSearch
from src.config import get_region_fields
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_models import VlmCombinedReply


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('reference_region_profile')

F = get_region_fields()

ITEM_BBOX = [0.1, 0.1, 0.9, 0.9]
# In SOURCE frame (the PUT route's default `frame='source'`), inside the
# item bbox above.
PROPOSED_BBOX = [0.3, 0.6, 0.6, 0.75]
SIBLING_BBOX = [0.15, 0.15, 0.2, 0.2]


def _seed_after_a_human_proposes_a_box() -> dict[str, Any]:
    """The item a person's ``PUT /crops/{crop_id}/regions`` leaves with no ``region_status`` in the
    request: a proposed box beside the untouched rejected sibling, nothing accepted, so
    ``pending_verification``."""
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
            {'box_id': 'b3', 'bbox_norm': PROPOSED_BBOX, 'state': 'proposed', 'source': 'human'},
        ],
        F.box_seq: 3,
        F.revision: 2,
    }


class TestPendingVerificationPreservesHumanBox:
    @pytest.mark.asyncio
    async def test_proposed_box_survives_reverification_with_sibling_intact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seeded = _seed_after_a_human_proposes_a_box()
        fake_os = _FakeOpenSearch({'c1': seeded}, search_delay=0.0, lag_searches=0)

        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[
                VlmBoxVerdict(box=1, bbox_correct=True, confidence='high', text_reply='DNV20')
            ],
        )
        await _drive_worker(
            tmp_path,
            monkeypatch,
            fake_os=fake_os,
            primary=None,
            segmenter=None,
            reply=reply,
        )

        doc = fake_os.live['c1']
        boxes_by_id = {b['box_id']: b for b in doc[F.boxes]}

        # B1: the human's proposed box (b3) is still present -- resolved
        # by the VLM (accepted here), never silently dropped.
        assert 'b3' in boxes_by_id, f'human box b3 missing from {boxes_by_id}'
        assert boxes_by_id['b3']['state'] == 'accepted'
        assert boxes_by_id['b3']['bbox_norm'] == PROPOSED_BBOX

        # The untouched rejected sibling (b2) is still present too --
        # never overwritten just because b3 went through verification.
        assert 'b2' in boxes_by_id, f'sibling box b2 missing from {boxes_by_id}'
        assert boxes_by_id['b2']['state'] == 'rejected'
        assert boxes_by_id['b2']['bbox_norm'] == SIBLING_BBOX

        # An accepted box exists -> item status is detected.
        assert doc[F.status] == 'detected'

    @pytest.mark.asyncio
    async def test_proposed_box_rejected_by_vlm_still_kept_reviewable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A VLM rejection of the re-verified box must still keep it (and
        its sibling) in the list -- never wipe the item back to empty."""
        seeded = _seed_after_a_human_proposes_a_box()
        fake_os = _FakeOpenSearch({'c1': seeded}, search_delay=0.0, lag_searches=0)

        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[VlmBoxVerdict(box=1, bbox_correct=False, confidence='high')],
        )
        await _drive_worker(
            tmp_path,
            monkeypatch,
            fake_os=fake_os,
            primary=None,
            segmenter=None,
            reply=reply,
        )

        doc = fake_os.live['c1']
        boxes_by_id = {b['box_id']: b for b in doc[F.boxes]}
        assert 'b3' in boxes_by_id
        assert boxes_by_id['b3']['state'] == 'rejected'
        assert 'b2' in boxes_by_id
        assert doc[F.status] == 'verify_rejected'
