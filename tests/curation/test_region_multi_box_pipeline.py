"""Multi-candidate (N>1) pipeline coverage.

Mutation testing found the earlier suite could not tell
N=1 from N>1 through the real streaming runner -- ``_drive_worker`` /
``_drive`` only ever fed one candidate per leg, so mutations like
forcing the selection cap to 1, misaligning verdicts with candidates, or
resetting the box-list revision at every write all survived the FULL
test suite. This module drives the real runner with 2-3 raw candidates
per leg and asserts PER-BOX outcomes distinctly.

Also covers the per-box embeddings: every ACCEPTED box gets its own vector
in ``region_box_embeddings`` (keyed by its final id and the geometry it was
computed from), never a rejected one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import _drive_worker, _item, _profile
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.cascade_detect.sanity import crop_norm_to_source_norm
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_models import VlmCombinedReply


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('reference_region_profile')


def _vlm_text(box: dict[str, Any]) -> str | None:
    """The text the VLM read for a stored box (its ``box_texts`` row)."""
    return next((t['text'] for t in box['texts'] if t['reader'] == 'vlm'), None)


MULTI_BOX_PROFILE = {'max_regions_per_item': 3}

# Three non-overlapping crop-frame boxes so class-agnostic NMS never
# merges them away -- the selection cap (max_regions_per_item=3) is the
# only thing gating how many survive.
BOX_A = (0.05, 0.05, 0.15, 0.15)
BOX_B = (0.40, 0.40, 0.55, 0.55)
BOX_C = (0.70, 0.70, 0.85, 0.85)


def _mixed_reply() -> VlmCombinedReply:
    """Box 1 rejected, boxes 2-3 accepted -- one candidate of each verdict
    kind, aligned by position."""
    return VlmCombinedReply(
        img_id='c1',
        region_visible=True,
        region_boxes=[
            VlmBoxVerdict(box=1, bbox_correct=False, confidence='high', text_reply=None),
            VlmBoxVerdict(box=2, bbox_correct=True, confidence='high', text_reply='DNV20'),
            VlmBoxVerdict(box=3, bbox_correct=True, confidence='medium', text_reply='XYZ99'),
        ],
    )


class TestDetectorLegMultiCandidate:
    @pytest.mark.asyncio
    async def test_three_raw_candidates_survive_selection_and_write_distinct_outcomes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        candidates = [
            RegionCandidate(bbox_norm=BOX_A, score=0.9, source='det'),
            RegionCandidate(bbox_norm=BOX_B, score=0.8, source='det'),
            RegionCandidate(bbox_norm=BOX_C, score=0.7, source='det'),
        ]
        await _drive_worker(
            tmp_path,
            monkeypatch,
            record=record,
            primary=candidates,
            segmenter=None,
            reply=_mixed_reply(),
            profile_overrides=MULTI_BOX_PROFILE,
        )
        (write,) = record.writes_of('c1')
        boxes = write.boxes
        # Mutation 1 (cap forced to 1): this alone kills it -- all 3
        # raw candidates must survive selection, not just the top-scored.
        assert len(boxes) == 3
        # Mutation 2 (verdicts misaligned with candidates): each box's
        # own state/text must match ITS OWN verdict, not a neighbour's.
        assert boxes[0]['state'] == 'rejected'
        assert boxes[0]['rejection_reason'] == 'region_visible_elsewhere'
        assert boxes[1]['state'] == 'accepted'
        assert _vlm_text(boxes[1]) == 'DNV20'
        assert boxes[2]['state'] == 'accepted'
        assert _vlm_text(boxes[2]) == 'XYZ99'
        # Distinct ids, scores preserved in selection (score) order.
        assert [b['box_id'] for b in boxes] == ['b1', 'b2', 'b3']
        assert [b['score'] for b in boxes] == [0.9, 0.8, 0.7]
        assert [b['state'] for b in boxes].count('accepted') == 2
        assert [b['state'] for b in boxes].count('rejected') == 1
        # Mutation 4 (current_src={} / revision reset every write): a
        # fresh item's first write is region_seq 1, box_seq 3 -- not reset.
        assert {b['region_seq'] for b in boxes} == {1}
        assert record._items[1].box_seq == 3
        assert write.status == 'detected'


class TestSegmenterLegMultiCandidate:
    @pytest.mark.asyncio
    async def test_three_raw_candidates_via_segmenter_leg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        # Top candidate's score (0.97) is ABOVE the skip-verify threshold
        # (_SKIP_VLM_VERIFY_SECONDARY_SCORE, default 0.95) on purpose --
        # with N=1 this score alone would bypass the VLM entirely
        # (skip_vlm_verify). Mutation 5 (skip-verify guard `len==1`
        # removed) would let that auto-skip fire here too; the guard
        # must keep it gated to the VLM whenever N>1.
        candidates = [
            RegionCandidate(bbox_norm=BOX_A, score=0.97, source='seg'),
            RegionCandidate(bbox_norm=BOX_B, score=0.8, source='seg'),
            RegionCandidate(bbox_norm=BOX_C, score=0.7, source='seg'),
        ]
        mocks = await _drive_worker(
            tmp_path,
            monkeypatch,
            record=record,
            primary=None,
            segmenter=candidates,
            reply=_mixed_reply(),
            profile_overrides=MULTI_BOX_PROFILE,
        )
        (write,) = record.writes_of('c1')
        boxes = write.boxes
        # Mutation 5 (skip-verify guard `len==1` removed): with N=3
        # candidates the VLM must still be the adjudicator -- the
        # high-confidence auto-skip never applies to a multi-candidate
        # set, so the combined VLM call must have actually run, and
        # 'skip_vlm_verify' must never appear in the chain.
        assert mocks['vlm'].label_combined_batch.await_count >= 1
        assert not any('skip_vlm_verify' in e for e in write.result['detector_chain'])
        assert len(boxes) == 3
        assert boxes[0]['state'] == 'rejected'
        assert boxes[1]['state'] == 'accepted'
        assert boxes[2]['state'] == 'accepted'
        assert all(b['detector'] == _profile().segmenter_name for b in boxes)


class TestCombinedVerdictAlignment:
    @pytest.mark.asyncio
    async def test_verdicts_align_by_position_not_reversed_or_shifted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation 2 dedicated check: swap the verdict order and every
        box's identity (bbox + text) must still track ITS candidate."""
        record = RecordStandIn({'c1': _item()})
        candidates = [
            RegionCandidate(bbox_norm=BOX_A, score=0.9, source='det'),
            RegionCandidate(bbox_norm=BOX_B, score=0.8, source='det'),
            RegionCandidate(bbox_norm=BOX_C, score=0.7, source='det'),
        ]
        # Only box 1 (BOX_A) is accepted; 2 and 3 rejected -- the
        # opposite pattern from the other tests in this module, so a
        # reversed/shifted alignment bug would flip which bbox ends up
        # 'accepted'.
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[
                VlmBoxVerdict(box=1, bbox_correct=True, confidence='high', text_reply='DNV20'),
                VlmBoxVerdict(box=2, bbox_correct=False, confidence='high'),
                VlmBoxVerdict(box=3, bbox_correct=False, confidence='high'),
            ],
        )
        await _drive_worker(
            tmp_path,
            monkeypatch,
            record=record,
            primary=candidates,
            segmenter=None,
            reply=reply,
            profile_overrides=MULTI_BOX_PROFILE,
        )
        boxes = {tuple(b['bbox']): b for b in record.writes_of('c1')[-1].boxes}
        source_a = tuple(crop_norm_to_source_norm(BOX_A, _item()['bbox_norm']))
        source_b = tuple(crop_norm_to_source_norm(BOX_B, _item()['bbox_norm']))
        source_c = tuple(crop_norm_to_source_norm(BOX_C, _item()['bbox_norm']))
        assert boxes[source_a]['state'] == 'accepted'
        assert _vlm_text(boxes[source_a]) == 'DNV20'
        assert boxes[source_b]['state'] == 'rejected'
        assert boxes[source_c]['state'] == 'rejected'


class TestPerBoxEmbeddings:
    @pytest.mark.asyncio
    async def test_embedding_and_region_verified_event_are_written_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R-M1 fix gate (2026-09-27 re-review): assert the real written
        output, not an internal helper -- moving status-writing into
        `bulk_writer._merge` once silently stopped the embed stage and
        `bulk_writer._publish_region_events` from seeing a `DETECTED`
        status, so no embedding and no `crop.region_verified` event were
        produced for any output.

        Drives the real runner with the embed stage genuinely enabled
        (``region_embed_ready=True`` + a stubbed engine) and event
        publishing genuinely enabled (a stubbed event client), then
        asserts directly on the item doc's ``region_box_embeddings`` and
        the published event body: ONLY the accepted box (the lower-scored
        second candidate here; the first is rejected) carries a vector,
        keyed by its final box id and the geometry it was cropped from.
        """
        record = RecordStandIn({'c1': _item()})
        rejected_cand = RegionCandidate(bbox_norm=BOX_A, score=0.9, source='det')
        accepted_cand = RegionCandidate(bbox_norm=BOX_B, score=0.7, source='det')
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[
                VlmBoxVerdict(box=1, bbox_correct=False, confidence='high'),
                VlmBoxVerdict(box=2, bbox_correct=True, confidence='high'),
            ],
        )

        import numpy as np

        import scripts.curation.worker.region_embed_stage as region_embed_stage_mod
        from scripts.curation.worker import bulk_writer as bulk_writer_mod
        from src.domain import frame_engine_outputs as engine_out

        # Which source-frame boxes the embed stage asked the engine to embed.
        crop_calls: list[Any] = []

        async def _engine(_pool: Any, _photo: Any, _plan: Any, rows: Any, *, caller: str) -> Any:
            crop_calls.extend(tuple(float(v) for v in r) for r in rows)
            vectors = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(rows), 1))
            # The photo's own row, then one row per box (pixels, sum, sum of squares) and (pixels, dark, bright).
            blur = np.tile(np.array([400, 0, 0], dtype=np.int64), (len(rows) + 1, 1))
            exposure = np.tile(np.array([400, 40, 40], dtype=np.int64), (len(rows) + 1, 1))
            outputs = {
                engine_out.CROP_EMBEDDINGS: vectors,
                engine_out.BLUR_SUMS: blur,
                engine_out.BOX_EXPOSURE: exposure,
            }
            return type('Answer', (), {'outputs': outputs})()

        async def _photo(path: str) -> str:
            return path

        monkeypatch.setattr(region_embed_stage_mod, 'call_frame_engine', _engine)
        monkeypatch.setattr(region_embed_stage_mod, 'photo_file_for_key', _photo)

        published: list[dict[str, Any]] = []

        class _FakeEventClient:
            async def post(self, url: str, json: Any = None, timeout: Any = None) -> None:
                published.append({'url': url, 'body': json})

        monkeypatch.setattr(bulk_writer_mod, '_EVENT_API_URL', 'http://fake-event-api')
        monkeypatch.setattr(bulk_writer_mod, 'event_client', lambda: _FakeEventClient())

        await _drive_worker(
            tmp_path,
            monkeypatch,
            record=record,
            primary=[rejected_cand, accepted_cand],
            segmenter=None,
            reply=reply,
            profile_overrides=MULTI_BOX_PROFILE,
            region_embed_ready=True,
        )

        assert record.status('c1') == 'detected'

        # The real written per-box embedding -- absent entirely under R-M1.
        assert record.vectors, 'no box embedding was written (R-M1 regression)'
        by_geometry = {tuple(b['bbox']): b for b in record.stored_boxes('c1')}
        source_b = tuple(crop_norm_to_source_norm(BOX_B, _item()['bbox_norm']))
        accepted_box = by_geometry[source_b]
        assert accepted_box['state'] == 'accepted'
        ((crop_id, box_id, vector),) = record.vectors
        assert crop_id == 'c1'
        assert box_id == accepted_box['box_id']
        assert list(vector[:3]) == pytest.approx([0.0, 1.0, 0.0])

        # Embedded from the ACCEPTED box only: the rejected (higher-scored)
        # candidate is never cropped for an embedding.
        assert crop_calls == [pytest.approx(source_b)]

        # The real published event -- absent entirely under R-M1.
        assert published, 'crop.region_verified event was never published (R-M1 regression)'
        assert published[-1]['body']['type'] == 'crop.region_verified'
        assert published[-1]['body']['crop_id'] == 'c1'
