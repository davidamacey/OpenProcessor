"""Selectable segmenter verification: per item (`region_run_verify`, stamped by an
assist run) and per project (`region_verify` in the VLM policy). `none` takes the
no-VLM acceptance path even when a VLM is active; an explicit `vlm` with no VLM fails
closed instead of being accepted unverified; the high-confidence skip-verify shortcut
applies only under `vlm`."""

from __future__ import annotations

from typing import Any

import pytest

from curation.record_stand_in import ItemWrite, RecordStandIn
from curation.region_cascade_helpers import _accept, _drive_worker, _item, _profile
from scripts.curation.worker import verify_choice, verify_policy
from src.services.detection.cascade_detect.candidate import RegionCandidate


pytestmark = [pytest.mark.usefixtures('reference_region_profile'), pytest.mark.asyncio]

PRIMARY = RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.9, source='det')
SEGMENT_HIT = RegionCandidate(bbox_norm=(0.3, 0.6, 0.6, 0.75), score=0.99, source='seg')


@pytest.fixture(autouse=True)
def _fresh_policy_cache() -> Any:
    verify_policy.reset_cache()
    yield
    verify_policy.reset_cache()


async def _drive(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, doc: dict[str, Any], **kw: Any
) -> tuple[dict[str, Any], ItemWrite, RecordStandIn]:
    record = RecordStandIn({'c1': doc})
    policy = kw.pop('policy', None)
    if policy is not None:
        from config_store.memory_settings import current

        current().policies['vlm_policy'] = {
            'scope': 'all',
            'revision': 1,
            'region_verify': policy,
        }
    mocks = await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=kw.pop('primary', PRIMARY),
        segmenter=kw.pop('segmenter', None),
        reply=_accept(),
        **kw,
    )
    return mocks, record.writes_of('c1')[-1], record


async def test_without_a_choice_and_without_a_vlm_the_item_is_still_accepted_as_before(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mocks, live, _ = await _drive(tmp_path, monkeypatch, _item(), vlm_active=False)

    assert live.status == 'detected'


async def test_the_project_policy_none_applies_to_items_without_a_choice(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mocks, live, _ = await _drive(tmp_path, monkeypatch, _item(), policy='none')

    assert mocks['vlm'].label_combined_batch.await_count == 0
    assert live.status == 'detected'
    assert [b['state'] for b in live.boxes] == ['accepted']


async def test_the_policy_default_still_verifies_with_the_vlm(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mocks, _, _ = await _drive(tmp_path, monkeypatch, _item())

    assert mocks['vlm'].label_combined_batch.await_count == 1


async def test_the_skip_verify_shortcut_applies_only_under_vlm(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('scripts.curation.worker.stage_sam._SKIP_VLM_VERIFY_SECONDARY_SCORE', 0.5)
    kw: dict[str, Any] = {'primary': None, 'segmenter': SEGMENT_HIT}

    _, none_live, _ = await _drive(tmp_path, monkeypatch, _item(), policy='none', **kw)
    assert none_live.result['skip_verify'] is not True

    verify_policy.reset_cache()
    _, vlm_live, _ = await _drive(tmp_path, monkeypatch, _item(), policy='vlm', **kw)
    assert vlm_live.result['skip_verify'] is True


async def test_the_effective_choice_is_item_then_policy_then_vlm() -> None:
    from scripts.curation.worker.state import _ItemTask

    def task(item: str | None, policy: str) -> Any:
        return _ItemTask(
            crop_id='c',
            image_path='/x',
            item_bbox_norm=(0, 0, 1, 1),
            region_status='pending_detection',
            class_name='',
            region_run_verify=item,
            policy_verify=policy,
        )

    assert verify_choice.effective_verify(task(None, 'vlm')) == 'vlm'
    assert verify_choice.effective_verify(task(None, 'none')) == 'none'
    assert verify_choice.effective_verify(task('vlm', 'none')) == 'vlm'
    assert verify_choice.effective_verify(task('none', 'vlm')) == 'none'
    assert _profile() is not None
