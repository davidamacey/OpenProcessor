"""Write-path stamping of the region-stage analyser (profile, revision, prompt pack) in ``bulk_writer.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from curation.record_stand_in import RecordStandIn
from curation.worker_hot_reload._helpers import _record
from scripts.curation.worker.bulk_writer import _bulk_update
from scripts.curation.worker.state import _ItemTask
from src.config import get_region_fields
from src.config.project_context import bind_project, current_project
from src.services.config_store.documents import activate, save_config
from src.services.config_store.store import get_config_store
from src.services.detection import profile_registry


if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any


pytestmark = pytest.mark.usefixtures('reference_region_profile')


# =============================================================================
# Write-path stamping
# =============================================================================


def _make_task(*, crop_id: str, status: str | None = 'pending') -> _ItemTask:
    return _ItemTask(
        project=current_project().record,
        crop_id=crop_id,
        image_path='/dev/null/never-read',
        item_bbox_norm=(0.1, 0.1, 0.5, 0.5),
        region_status=status,
        class_name='audi',
    )


async def _write_one(monkeypatch: pytest.MonkeyPatch, *, vlm_called: bool) -> RecordStandIn:
    F = get_region_fields()
    record = RecordStandIn({'a': {F.status: 'pending_detection'}})
    record.install(monkeypatch)
    a = _make_task(crop_id='a', status='pending_detection')
    a.update_doc = {F.status: 'detected', F.max_score: 0.9}
    a.vlm_called = vlm_called
    n_written, _ = await _bulk_update([a])
    assert n_written == 1
    return record


def _region_stage_params(record: RecordStandIn) -> Mapping[str, Any]:
    ((analyser_id, _identity),) = (
        (k, v) for k, v in record.analysers.items() if v[0] == 'region_stage'
    )
    return record.analyser_params[analyser_id]


@pytest.mark.asyncio
async def test_bulk_write_stamps_region_profile_and_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    record = await _write_one(monkeypatch, vlm_called=True)
    active_profile = profile_registry.get_active_region_profile()
    assert active_profile is not None
    params = _region_stage_params(record)
    assert params['profile'] == active_profile.name
    # env-registered (never activated through the store) -- no revision.
    assert params['revision'] is None
    assert params['pack']
    # The result row points at this analyser.
    assert record.writes[0].result['analyser_id'] in record.analysers


@pytest.mark.asyncio
async def test_bulk_write_names_no_vlm_when_no_vlm_call_happened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write whose task never involved a VLM call must not claim one ran: no VLM
    analyser and no VLM class opinion. (The prompt pack is a param of the region stage on
    every run, a deliberate change of step 2.)"""
    record = await _write_one(monkeypatch, vlm_called=False)
    assert not any(kind == 'vlm' for kind, _name, _version in record.analysers.values())
    assert record.writes[0].table('class_opinions') == []


@pytest.mark.asyncio
async def test_bulk_write_stamps_store_activated_profile_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile activated through the store (with a revision) stamps
    that revision, not ``None`` -- distinguishing a stored activation
    from the env/file default."""
    project = _record('wheel-project')

    active_profile = profile_registry.get_active_region_profile()
    assert active_profile is not None

    with bind_project(project):
        store = get_config_store(mode='pinned')
        doc, _ = await save_config(
            kind='region_profile',
            name=f'stored_{active_profile.name}',
            body={},
            expected_revision=None,
        )
        await activate(
            axis='detection_profile',
            name=doc.name,
            revision=doc.revision,
            expected_active=None,
        )
        await store.refresh()
        store.pin_active()

        record = await _write_one(monkeypatch, vlm_called=False)
        assert _region_stage_params(record)['revision'] == doc.revision
