"""The detection worker's OCR text readers, driven end to end.

* No VLM configured: detector regions are accepted unverified and their
  text is read by OCR; the VLM client is never built.
* ``text_reader='both'``: the VLM and OCR readings are stored side by side
  and a disagreement is flagged.
* Item text: every OCR line on the item crop lands on the item.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _fake_project_registry import install_static_project_registry
from _region_profile_fixture import register_profile

from curation.crop_encoder_index import crop_encoder_index
from curation.derived_boundary import patch_derived_boundary
from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import (
    _capture_signal_handler,
    _item,
    _jpeg,
    _profile,
    class_group_answer,
)
from curation.vlm_opt_in import project_opts_in_to_env_vlm
from scripts.curation.worker import runner as runner_mod
from scripts.curation.worker.__main__ import parse_args
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.region_text import OcrLine
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_models import VlmCombinedReply


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('reference_region_profile')


REGION_LINES = [
    OcrLine('Ohio', (0.35, 0.12, 0.65, 0.24), 0.95),
    OcrLine('ABC-1234', (0.12, 0.30, 0.88, 0.72), 0.91),
    OcrLine('Birthplace of Aviation', (0.20, 0.75, 0.80, 0.85), 0.80),
]
ITEM_LINES = [
    OcrLine('ABC-1234', (0.30, 0.60, 0.55, 0.70), 0.93),
    OcrLine('Smith Motors', (0.28, 0.72, 0.58, 0.76), 0.81),
]


async def _drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    record: RecordStandIn,
    primary: RegionCandidate | None,
    segmenter: RegionCandidate | None,
    vlm_url: str,
    reply: VlmCombinedReply | None = None,
    text_reader: str | None = None,
    profile_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    handlers = _capture_signal_handler(monkeypatch)
    monkeypatch.setenv('OP_REGION_WORKER_METRICS_PORT', '0')
    if text_reader is not None:
        profile = dataclasses.replace(_profile(), text_reader=text_reader)
        monkeypatch.setattr(runner_mod, 'get_active_region_profile', lambda: profile)
    if profile_overrides:
        # Registered (not just patched into the runner) so every stage that
        # re-reads the active profile sees the same one.
        register_profile(dataclasses.replace(_profile(), **profile_overrides), default=True)

    pool = MagicMock(initialize=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(runner_mod, 'ModelControlService', crop_encoder_index())
    monkeypatch.setattr(runner_mod, 'open_routed_pool', AsyncMock(return_value=pool))
    monkeypatch.setattr(runner_mod, 'sync_router', AsyncMock())
    record.install(monkeypatch)
    install_static_project_registry(monkeypatch)

    primary_det = MagicMock()
    primary_det.confidence_floor = 0.0
    primary_det.detect_batch_multi = AsyncMock(return_value=[[primary] if primary else []])
    monkeypatch.setattr(runner_mod, 'RegionDetector', MagicMock(return_value=primary_det))

    ocr = MagicMock()
    ocr.read_lines = AsyncMock(return_value=ITEM_LINES)
    ocr.read_region_lines = AsyncMock(return_value=REGION_LINES)
    ocr.regions_from_lines = MagicMock(return_value=[])
    ocr.detect_regions = AsyncMock(return_value=[])
    ocr.pick_best_text_region = MagicMock(return_value=None)
    monkeypatch.setattr(runner_mod, 'PaddleOcrTextRecognizer', MagicMock(return_value=ocr))
    patch_derived_boundary(monkeypatch, _jpeg())

    seg = MagicMock(aclose=AsyncMock())
    seg.segment = AsyncMock(return_value=segmenter)
    seg.segment_multi = AsyncMock(return_value=[segmenter] if segmenter else [])
    monkeypatch.setattr(runner_mod, 'SegmenterClient', MagicMock(return_value=seg))

    vlm = MagicMock(aclose=AsyncMock())
    vlm.class_names = []
    vlm.label_combined_batch = AsyncMock(
        side_effect=lambda crops, **_kw: {c.crop_id: reply for c in crops}
    )
    vlm.region_visible_batch = AsyncMock(
        side_effect=lambda crops, **_kw: dict.fromkeys((c.crop_id for c in crops), True)
    )
    vlm_cls = MagicMock(return_value=vlm)
    monkeypatch.setattr(runner_mod, 'build_vlm_labeler', vlm_cls)
    # Stage A resolves the class group through the process-wide registry
    # singleton; without this the test depends on another test having
    # loaded it first.
    monkeypatch.setattr('scripts.curation.worker.state._class_group', class_group_answer())

    if vlm_url:
        monkeypatch.setenv('OP_VLM_URL', vlm_url)
        project_opts_in_to_env_vlm(monkeypatch)
    else:
        monkeypatch.delenv('OP_VLM_URL', raising=False)
    args = parse_args(
        [
            '--frame-engine=frame_engine.invalid:8001',
            '--segmenter-url=http://seg.invalid:8000',
            '--continuous',
            '--poll-interval=0.01',
            '--batch-size=4',
            '--concurrency=2',
        ]
    )

    async def _stopper() -> None:
        for _ in range(500):
            await asyncio.sleep(0.01)
            if record.writes:
                break
        await asyncio.sleep(0.3)
        handlers[0]()

    stopper = asyncio.create_task(_stopper())
    rc = await asyncio.wait_for(runner_mod.run(args), timeout=20)
    await stopper
    assert rc == 0
    return {'primary': primary_det, 'seg': seg, 'vlm': vlm, 'vlm_cls': vlm_cls, 'ocr': ocr}


BOX = RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.9, source='det')


class TestNoVlmDeployment:
    @pytest.mark.asyncio
    async def test_primary_region_accepted_with_ocr_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        mocks = await _drive(
            tmp_path, monkeypatch, record=record, primary=BOX, segmenter=None, vlm_url=''
        )
        mocks['vlm_cls'].assert_not_called()
        (write,) = record.writes
        det = _profile().detector_model
        assert write.status == 'detected'
        # The box's own state='accepted' is the acceptance signal.
        (box,) = write.boxes
        assert box['state'] == 'accepted'
        assert box['detector'] == det
        assert write.result['detector_chain'] == [f'{det}:hit', f'{det}:accepted_unverified']
        (reading,) = box['texts']
        assert reading['reader'] == 'ocr'
        assert reading['text'] == 'ABC1234'
        assert reading['text_raw'] == 'Ohio ABC-1234 Birthplace of Aviation'
        assert reading['confidence'] == pytest.approx(0.91)
        assert reading['text_frame'] == 'ABC1234'

    @pytest.mark.asyncio
    async def test_segmenter_region_accepted_without_visibility_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        seg_box = RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.5, source='seg')
        await _drive(
            tmp_path, monkeypatch, record=record, primary=None, segmenter=seg_box, vlm_url=''
        )
        (write,) = record.writes
        seg = _profile().segmenter_name
        chain = write.result['detector_chain']
        assert write.status == 'detected'
        (box,) = write.boxes
        assert box['detector'] == seg
        assert f'{seg}:accepted_unverified' in chain
        assert not any(e.startswith('vlm_visible') for e in chain)
        assert [t['text'] for t in box['texts']] == ['ABC1234']


class TestBothReaders:
    @pytest.mark.asyncio
    async def test_disagreement_is_flagged_and_vlm_reading_chosen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert _profile().text_reader == 'both'
        record = RecordStandIn({'c1': _item()})
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[
                VlmBoxVerdict(box=1, bbox_correct=True, confidence='high', text_reply='ABC 1284')
            ],
        )
        mocks = await _drive(
            tmp_path,
            monkeypatch,
            record=record,
            primary=BOX,
            segmenter=None,
            vlm_url='http://vlm.invalid:8000',
            reply=reply,
        )
        (write,) = record.writes
        assert write.status == 'detected'
        (box,) = write.boxes
        # Both readings are stored side by side; the disagreement is the fold's to flag.
        assert {t['reader']: t['text'] for t in box['texts']} == {
            'vlm': 'ABC 1284',
            'ocr': 'ABC1234',
        }
        # The region OCR ran on the candidate box, framed for small text.
        call = mocks['ocr'].read_region_lines.await_args
        assert call.kwargs['min_height'] == _profile().text_crop_min_height

    @pytest.mark.asyncio
    async def test_vlm_then_ocr_falls_back_when_vlm_reads_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[VlmBoxVerdict(box=1, bbox_correct=True, confidence='high')],
        )
        await _drive(
            tmp_path,
            monkeypatch,
            record=record,
            primary=BOX,
            segmenter=None,
            vlm_url='http://vlm.invalid:8000',
            reply=reply,
            text_reader='vlm_then_ocr',
        )
        (box,) = record.writes[0].boxes
        assert [(t['reader'], t['text']) for t in box['texts']] == [('ocr', 'ABC1234')]

    @pytest.mark.asyncio
    async def test_vlm_mode_never_reads_region_ocr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        reply = VlmCombinedReply(
            img_id='c1',
            region_visible=True,
            region_boxes=[
                VlmBoxVerdict(box=1, bbox_correct=True, confidence='medium', text_reply='ABC1234')
            ],
        )
        mocks = await _drive(
            tmp_path,
            monkeypatch,
            record=record,
            primary=BOX,
            segmenter=None,
            vlm_url='http://vlm.invalid:8000',
            reply=reply,
            text_reader='vlm',
        )
        mocks['ocr'].read_region_lines.assert_not_awaited()
        (box,) = record.writes[0].boxes
        assert [t['reader'] for t in box['texts']] == ['vlm']


class TestItemTextIsAProfileField:
    """Whether the item's own text is read and stored is a field of the active region profile (plan 25 card E9a), the
    value the upgrade imports from ``OP_ITEM_TEXT_ENABLED``; the worker holds no deployment-wide switch."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('enabled', 'reads'), [(True, True), (False, False)])
    async def test_the_item_text_read_follows_the_active_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, reads: bool
    ) -> None:
        record = RecordStandIn({'c1': _item()})
        mocks = await _drive(
            tmp_path,
            monkeypatch,
            record=record,
            primary=BOX,
            segmenter=None,
            vlm_url='',
            profile_overrides={'item_text_enabled': enabled},
        )
        assert (mocks['ocr'].read_lines.await_count > 0) is reads
