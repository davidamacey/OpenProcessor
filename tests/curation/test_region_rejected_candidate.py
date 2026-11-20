"""A verifier-rejected box stays reviewable and reversible (DQ-B2).

The worker keeps the box the verifier rejected (with its detector, score
and source) as a ``rejected`` entry of ``region_boxes`` plus the
rejection reason -- never as an accepted region.
``GET /regions?status=verify_rejected`` lists those items, and a human
reversal (the whole-set confirm, or the per-box accept) turns the box
into an accepted one with the detector's provenance kept, undoable
through the claim log.

The reversal is the person's act: its builder runs on the item the fold made of the worker's
boxes, and the item is folded again with the act's claims in the log.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import _drive_worker, _item, _profile
from curation.seen_fakes import machine_inputs, refolded_after
from src.config import get_region_fields
from src.config.region_rejection import REJECT_REASON_HUMAN, REJECT_REASON_SANITY_PREFIX
from src.domain.region_boxes import RegionBoxWriteError
from src.domain.results import MachineBox
from src.services.curation.edit_history import EditKind, restore_edit_state
from src.services.curation.region_box_edits import patch_builder, put_builder, status_builder
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_models import VlmCombinedReply


# No-profile gating contract: this file exercises region routes, which
# require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.fold_state import BoxState, ItemFold


F = get_region_fields()
CANDIDATE = (0.3, 0.6, 0.4, 0.65)
SANITY = f'{REJECT_REASON_SANITY_PREFIX}degenerate_zero_size'


def _rejected(box_id: str = 'b1', **over: Any) -> MachineBox:
    kwargs: dict[str, Any] = {
        'box_id': box_id,
        'bbox': CANDIDATE,
        'state': 'rejected',
        'region_seq': 1,
        'score': 0.81,
        'detector': 'det_model',
        'detector_version': '3',
        'source': 'detector',
        'rejection_reason': 'region_visible_elsewhere',
        'bbox_correct': False,
    }
    kwargs.update(over)
    return MachineBox(**kwargs)


def _by_id(fold: ItemFold) -> dict[str, BoxState]:
    return {b.box_id: b for b in fold.boxes}


class TestWorkerKeepsTheCandidate:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures('reference_region_profile')
    async def test_streaming_worker_stores_the_rejected_candidate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        await _drive_worker(
            tmp_path,
            monkeypatch,
            record=record,
            primary=RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.77, source='det'),
            segmenter=None,
            reply=VlmCombinedReply(
                img_id='c1',
                region_visible=True,
                region_boxes=[VlmBoxVerdict(box=1, bbox_correct=False, confidence=None)],
            ),
        )
        (write,) = record.writes_of('c1')
        det = _profile().detector_model
        assert write.status == 'verify_rejected'
        box = write.boxes[0]
        assert box['state'] == 'rejected'
        assert box['bbox'] == pytest.approx([0.34, 0.58, 0.58, 0.7])
        assert box['score'] == pytest.approx(0.77)
        assert box['detector'] == det
        assert box['source'] == 'detector'
        assert box['rejection_reason'] == 'region_visible_elsewhere'
        # R-M4: a fully-rejected combined-VLM write must never mark the
        # item `verified` -- the VLM DID answer, but it rejected the only
        # candidate, so no region was ever confirmed.
        assert write.result['verified'] is False


def _assert_reopened_with_provenance(fold: ItemFold, box_id: str = 'b1') -> None:
    """The reversed rejection: the box is accepted, keeps the detector's
    provenance (a human accepting a box doesn't change who found it), and
    carries no rejection reason."""
    box = _by_id(fold)[box_id]
    assert box.state == 'accepted'
    assert tuple(box.bbox) == CANDIDATE
    assert box.score == 0.81
    assert box.detector == 'det_model'
    assert box.detector_version == '3'
    assert box.source == 'detector'
    assert box.rejection_reason is None
    assert fold.state.region_status == 'detected'
    assert fold.state.region_count == 1
    assert fold.state.region_rejected_count == 0


def _verify_rejected(*boxes: MachineBox) -> Any:
    return machine_inputs(boxes, status='verify_rejected')


class TestHumanReversal:
    def test_whole_set_confirm_reopens_the_box_with_its_provenance(self) -> None:
        fold = refolded_after(
            _verify_rejected(_rejected()),
            status_builder('detected', rejection_reason=None, expected_revision=None, op_id='o'),
        )
        _assert_reopened_with_provenance(fold)
        assert fold.state.region_validated is True
        assert fold.state.region_verifier == 'human'

    def test_per_box_accept_reverses_the_rejection_with_its_provenance(self) -> None:
        fold = refolded_after(
            _verify_rejected(_rejected()),
            patch_builder('b1', state='accepted', text=None, expected_revision=None, op_id='o'),
        )
        _assert_reopened_with_provenance(fold)
        assert fold.state.region_validated is True
        assert fold.state.region_verifier == 'human'

    def test_false_positive_keeps_the_box(self) -> None:
        fold = refolded_after(
            _verify_rejected(_rejected()),
            status_builder(
                'false_positive', rejection_reason=None, expected_revision=None, op_id='o'
            ),
        )
        box = _by_id(fold)['b1']
        assert fold.state.region_status == 'false_positive'
        assert box.state == 'false_positive'
        assert tuple(box.bbox) == CANDIDATE
        assert box.detector == 'det_model'
        # The verdict that made it a rejected box does not outlive the
        # transition (m5): a false-positive box carries no stale reason.
        assert box.rejection_reason is None

    def test_put_accepting_the_stored_box_is_a_confirmation(self) -> None:
        fold = refolded_after(
            _verify_rejected(_rejected()),
            put_builder(
                [{'box_id': 'b1', 'bbox_norm': CANDIDATE, 'state': 'accepted'}],
                frame='source',
                whole_set_status=None,
                expected_revision=None,
                op_id='o',
            ),
        )
        _assert_reopened_with_provenance(fold)
        assert fold.state.region_verifier == 'human'

    def test_put_of_a_new_box_replaces_the_rejected_one(self) -> None:
        fold = refolded_after(
            _verify_rejected(_rejected()),
            put_builder(
                [{'box_id': None, 'bbox_norm': (0.31, 0.61, 0.42, 0.66)}],
                frame='source',
                whole_set_status=None,
                expected_revision=None,
                op_id='o',
            ),
        )
        (box,) = fold.boxes
        assert box.box_id == 'b2'
        assert box.detector == 'human'
        assert box.state == 'accepted'
        assert fold.state.region_status == 'detected'
        assert fold.state.region_rejected_count == 0

    def test_confirm_without_a_box_is_still_refused(self) -> None:
        with pytest.raises(RegionBoxWriteError, match='no_boxes'):
            refolded_after(
                _verify_rejected(),
                status_builder(
                    'detected', rejection_reason=None, expected_revision=None, op_id='o'
                ),
            )

    def test_confirm_never_reopens_a_human_rejected_or_sanity_rejected_box(self) -> None:
        """A whole-set CONFIRM must only reopen a box the VERIFIER rejected -- never a human's own
        per-box rejection, and never a sanity-gate reject. Neither is reopenable, so CONFIRM is
        refused and no claim is made."""
        inputs = machine_inputs(
            [
                _rejected('b1', rejection_reason=REJECT_REASON_HUMAN),
                _rejected('b2', bbox=(0.3, 0.3, 0.31, 0.31), rejection_reason=SANITY),
            ],
            status='detection_failed',
        )
        with pytest.raises(RegionBoxWriteError, match='no_accepted_box'):
            refolded_after(
                inputs,
                status_builder(
                    'detected', rejection_reason=None, expected_revision=None, op_id='o'
                ),
            )

    def test_confirm_only_reopens_the_verifier_rejected_box_in_a_mixed_set(self) -> None:
        """A whole-set CONFIRM over a box a human rejected plus a box the VERIFIER rejected must
        reopen only the verifier one."""
        fold = refolded_after(
            _verify_rejected(
                _rejected('b1', rejection_reason=REJECT_REASON_HUMAN),
                _rejected('b2', score=0.9),
            ),
            status_builder('detected', rejection_reason=None, expected_revision=None, op_id='o'),
        )
        by_id = _by_id(fold)
        assert by_id['b1'].state == 'rejected'
        assert by_id['b2'].state == 'accepted'


def test_undo_of_an_older_snapshot_leaves_fields_it_never_recorded() -> None:
    entry = {'kind': 'region', 'state': {F.status: 'detected'}}
    restored = restore_edit_state(entry, EditKind.REGION, current={F.revision: 4})
    assert restored[F.status] == 'detected'
    assert F.boxes not in restored
    # A restore is a write: the revision moves forward from the stored one.
    assert restored[F.revision] == 5
