"""The crop region stage's tier-3 gate and per-project stage pause, driven through the
streaming worker (``_drive_worker``): skipped items are stamped and never lost, a
human-owned class is never skipped, a paused stage touches nothing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import _accept, _drive_worker, _item
from scripts.curation._project_worker_utils import REGION_STAGE_PAUSED_FLAG_NAME


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures('reference_region_profile')

GATED = {
    'gate_hit_rate': True,
    'gate_hit_window': 1,
    'gate_hit_miss_threshold': 1,
    'gate_hit_sample_floor': 0.0,
}


def _items(n: int, **overrides: Any) -> dict[str, dict[str, Any]]:
    out = {}
    for i in range(n):
        doc = {
            **_item(),
            **overrides,
            'crop_id': f'c{i}',
            'created_at': f'2026-09-24T00:00:0{i}+00:00',
        }
        out[f'c{i}'] = doc
    return out


async def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docs: dict, **kw: Any) -> tuple:
    record = RecordStandIn(docs)
    mocks = await _drive_worker(
        tmp_path,
        monkeypatch,
        record=record,
        primary=None,
        segmenter=None,
        reply=_accept(),
        until_writes=kw.pop('until_writes', len(docs)),
        **kw,
    )
    return record, mocks


@pytest.mark.asyncio
async def test_off_by_default_every_item_gets_its_segmenter_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, mocks = await _run(tmp_path, monkeypatch, _items(4))
    assert mocks['seg'].segment_multi.await_count == 4
    assert all(not w.result['gate_skip'] for w in record.writes)


@pytest.mark.asyncio
async def test_a_missing_class_is_skipped_stamped_and_stays_rerunnable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, mocks = await _run(tmp_path, monkeypatch, _items(4), profile_overrides=GATED)
    skipped = [w for w in record.writes if w.result['gate_skip']]
    asked = mocks['seg'].segment_multi.await_count
    assert skipped, 'once the class missed, the next items are skipped'
    assert asked + len(skipped) == 4  # every item was either looked at or stamped
    for write in skipped:
        assert write.status == 'no_region_box'
        assert write.result['gate_skip'] == 'tier3_hit_rate'
        assert 'gate:tier3_hit_rate' in write.result['detector_chain']


@pytest.mark.asyncio
async def test_a_human_owned_class_is_never_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, mocks = await _run(
        tmp_path,
        monkeypatch,
        _items(4, class_source='human', class_validated=True),
        profile_overrides=GATED,
    )
    assert mocks['seg'].segment_multi.await_count == 4
    assert all(not w.result['gate_skip'] for w in record.writes)


@pytest.mark.asyncio
@pytest.mark.parametrize('fetch_sees_pause', [True, False])
async def test_a_paused_region_stage_runs_nothing_and_loses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch_sees_pause: bool
) -> None:
    # False: the producer still fetches the project (as for an item already
    # queued when the pause lands), so only the consumer-side guard holds it.
    if not fetch_sees_pause:
        monkeypatch.setattr(
            'scripts.curation.worker.fairness.is_region_stage_paused', lambda _record: False
        )
    import src.config.curation_accessors as curation_config

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(curation_config, '_default_curation_config', None)
    state_dir = tmp_path / 'state' / 'projects' / 'default'
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / REGION_STAGE_PAUSED_FLAG_NAME).touch()
    record, mocks = await _run(tmp_path, monkeypatch, _items(2), until_writes=0)
    assert record.writes == []
    assert mocks['seg'].segment_multi.await_count == 0
    assert {record.status(c) for c in ('c0', 'c1')} == {'pending_detection'}
