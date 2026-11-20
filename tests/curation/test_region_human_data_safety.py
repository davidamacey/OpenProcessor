"""A re-verify or a no-VLM accept never overwrites what a person stored, and
never leaves a stored ``proposed`` box unresolved (issue #57).

A person's own box, cluster and text are claims in tables the worker never writes; the worker's rows
are machine boxes and ``reader`` readings. The claim side is
``tests/db/test_region_writes.py::test_a_worker_write_keeps_the_persons_box_and_grows_the_revision``
(pending the wave run); these tests pin what the worker hands the record."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import _drive_worker
from src.config import get_region_fields
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_models import VlmCombinedReply

from .test_region_pending_verification import PROPOSED_BBOX, _seed_pending_verification
from .test_region_text_worker import _drive


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('reference_region_profile')

F = get_region_fields()
SECOND_BBOX = [0.5, 0.2, 0.8, 0.4]


def _accept(text: str) -> VlmCombinedReply:
    return VlmCombinedReply(
        img_id='c1',
        region_visible=True,
        region_boxes=[VlmBoxVerdict(box=1, bbox_correct=True, confidence='high', text_reply=text)],
    )


@pytest.mark.asyncio
async def test_reverify_keeps_the_box_geometry_and_files_no_human_chain_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = RecordStandIn({'c1': _seed_pending_verification()})

    await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=None,
        segmenter=None,
        reply=_accept('WRONG'),
    )

    (write,) = record.writes
    box = next(b for b in write.boxes if b['box_id'] == 'b3')
    assert box['state'] == 'accepted'
    assert box['bbox'] == PROPOSED_BBOX
    # The worker's reading is a machine reading; a person's text is a claim it never writes.
    assert {t['reader'] for t in box['texts']} <= {'vlm', 'ocr'}
    # A cluster placement is not the worker's.
    assert not [k for k in box if k.startswith('cluster')]
    assert set(write.rows) <= {'item_region_results', 'region_boxes', 'box_texts', 'class_opinions'}
    chain = write.result['detector_chain'] or []
    assert not [e for e in chain if e.startswith('human:')], chain


@pytest.mark.asyncio
async def test_a_status_change_racing_a_vlm_verdict_leaves_no_verified_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = RecordStandIn({'c1': _seed_pending_verification()})
    calls: list[int] = []

    def person_takes_the_item(crops: list[Any], **_kw: Any) -> dict[str, Any]:
        if not calls:
            calls.append(1)
            record.reset('c1', 'detected')
        return {c.crop_id: _accept('DNV20') for c in crops}

    await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=None,
        segmenter=None,
        reply=_accept('DNV20'),
        combined_side_effect=person_takes_the_item,
        until_writes=1,
    )

    # The result was computed against pending_verification; the item left it, so nothing is stored.
    assert record.writes == []
    assert record.status('c1') == 'detected'


def _seed_two_proposed() -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        'image_path': '/nonexistent/source.jpg',
        'bbox_norm': [0.1, 0.1, 0.9, 0.9],
        F.status: 'pending_verification',
        'class_name': 'sedan',
        'class_source': 'classifier_model',
        'confidence': 0.95,
        F.boxes: [
            {'box_id': 'b1', 'bbox_norm': PROPOSED_BBOX, 'state': 'proposed'},
            {'box_id': 'b2', 'bbox_norm': SECOND_BBOX, 'state': 'proposed'},
        ],
        F.box_seq: 2,
        F.revision: 1,
    }


@pytest.mark.asyncio
async def test_no_vlm_accept_resolves_every_proposed_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = RecordStandIn({'c1': _seed_two_proposed()})

    await _drive(
        tmp_path,
        monkeypatch,
        record=record,
        primary=None,
        segmenter=None,
        vlm_url='',
    )

    (write,) = record.writes
    assert [b['state'] for b in write.boxes] == ['accepted', 'accepted']
    assert write.status == 'detected'
