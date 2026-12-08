"""Each ``vlm_called`` write site in the detection worker actually gets exercised by a test that would fail if
that flag write were removed or set wrong.

Before this file, only the bulk-writer *gate* was tested
(``worker_hot_reload/test_worker_bulk_write_stamps.py::test_bulk_write_does_not_stamp_pack_when_no_vlm_call_happened``)
-- proving the writer reads ``task.vlm_called`` correctly, never that any
of the four production call sites (the reviewer's mutation removed all
four ``vlm_called = True`` assignments and the full-suite pass/fail
outcome did not change outside that one test) actually *sets* it right.

Call sites covered here (the old per-crop cascade
``_process_crop`` / ``combined.py`` cohort path was deleted once
``runner.py``'s streaming pipeline became the only production cascade --
its two ``vlm_called`` sites are gone with it, ported below onto the two
that remain):
* the Stage A visibility batch (``runner.py``'s ``region_visible_batch``
  call), and
* the Stage B combined batch (``runner.py``'s ``label_combined_batch`` call),

plus one negative case: the secondary-segmenter's high-confidence
auto-skip path (``runner.py``'s ``_SKIP_VLM_VERIFY_SECONDARY_SCORE``
fast path) must NOT set ``vlm_called``, even with a VLM configured,
because it never calls it -- stamping ``vlm_prompt_pack`` there would
falsely claim a VLM ran.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import _accept as _combined_accept, _drive_worker, _item
from src.config.region_state import RegionStatus
from src.services.detection.cascade_detect.candidate import RegionCandidate


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('reference_region_profile')


def _pack_stamps(record: RecordStandIn) -> list[Any]:
    """The prompt pack the region-stage analyser was created with (the record's stamp of a run)."""
    return [p['pack'] for p in record.analyser_params.values() if p.get('pack')]


@pytest.mark.asyncio
async def test_stage_a_visibility_batch_sets_vlm_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner Stage A's ``region_visible_batch`` call (runner.py:919-924)
    stamps every chunked task with a jpeg ``vlm_called = True`` before it
    even knows the verdict. Driven with ``visible=False`` so the item
    terminates at Stage A (``no_region_visible``) without ever reaching
    Stage B's ``label_combined_batch`` -- the resulting write's
    ``vlm_prompt_pack`` stamp can only be Stage A's doing."""
    record = RecordStandIn({'c1': _item()})
    await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=None,
        segmenter=None,
        reply=_combined_accept(),
        visible=False,
    )
    (write,) = record.writes
    assert write.status == RegionStatus.NO_REGION_VISIBLE
    assert _pack_stamps(record)


@pytest.mark.asyncio
async def test_stage_b_combined_batch_sets_vlm_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner Stage B's ``label_combined_batch`` call (runner.py:1286-1294)
    stamps every chunked task with a jpeg ``vlm_called = True`` -- the
    resulting ``detected`` write carries ``vlm_prompt_pack``."""
    record = RecordStandIn({'c1': _item()})
    await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.9, source='det'),
        segmenter=None,
        reply=_combined_accept(),
    )
    (write,) = record.writes
    assert write.status == 'detected'
    assert _pack_stamps(record)


@pytest.mark.asyncio
async def test_segmenter_auto_skip_does_not_call_the_combined_vlm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """runner.py's high-confidence secondary-segmenter fast path
    (``stage_a_sam_consumer``'s ``_SKIP_VLM_VERIFY_SECONDARY_SCORE``
    branch) bypasses the combined (class + region-verify) VLM call
    entirely for this box -- a regression that routed it through
    ``combined_q`` anyway would introduce a redundant VLM round trip
    ``_SKIP_VLM_VERIFY_SECONDARY_SCORE`` exists to avoid.

    Note: this crop still visits the cheap Stage A visibility pre-filter
    first (``vlm_visible_q`` — every primary-miss crop does, whether a
    VLM is configured or not), so ``vlm_prompt_pack`` legitimately IS
    stamped from that call; it is not evidence the combined call ran.
    """
    record = RecordStandIn({'c1': _item()})
    mocks = await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=None,
        segmenter=RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.99, source='sam'),
        reply=_combined_accept(),
        visible=True,
    )
    (write,) = record.writes
    assert write.result['skip_verify'] is True  # confirms the fast path actually fired
    assert write.status == 'detected'
    mocks['vlm'].label_combined_batch.assert_not_awaited()
