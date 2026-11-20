"""The ``detect`` scope: re-run the ingest detectors on a stored image and
merge under the lock rule (a proposal never overwrites a human or imported
label; stale unlocked machine items go; new ones arrive)."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from curation.engine_fakes import Engine
from curation.reprocess_fixtures import (
    FakeTriton,
    docs,
    jpeg_bytes,
    make_fake,
    make_service,
    seed_search_from_record,
    servable_root,
)
from src.config import curation_accessors
from src.services.curation import engine_detect
from src.services.curation.reprocess import apply_reprocess, plan_reprocess
from src.services.curation.reprocess_models import ReprocessRequest, ReprocessTargets


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record

    from curation.query_fakes import QueryFakeOpenSearch
    from src.services.curation.ingest import CurationIngestService


pytestmark = pytest.mark.usefixtures('photo_front')

NET = 320
D1 = (0.05, 0.05, 0.6, 0.6, 0.9, 1)
D2 = (0.65, 0.65, 0.95, 0.95, 0.9, 0)
HUMAN = {
    'class_source': 'human',
    'label_source': 'human',
    'class_id': 0,
    'class_name': 'gadget',
    'class_validated': True,
}


class _Detector:
    """The engine's ``detect`` answers, scripted as the host-stage fake scripted them (fractions
    of the network input); ``calls`` counts the engine calls that ran the detector."""

    def __init__(self, engine: Engine, host: FakeTriton, detections: list[tuple[Any, ...]]) -> None:
        self._engine = engine
        self.engine = engine
        self.host = host
        self.detections = detections

    @property
    def detections(self) -> list[tuple[Any, ...]]:
        return self._rows

    @detections.setter
    def detections(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows
        self._engine.detections = np.array(
            [
                (x1 * NET, y1 * NET, x2 * NET, y2 * NET, score, cls)
                for x1, y1, x2, y2, score, cls in rows
            ],
            np.float32,
        ).reshape(-1, 6)

    @property
    def calls(self) -> int:
        return sum(1 for c in self._engine.calls if c['plan'].runs('detect'))


def _written(record: Record, crop_id: str) -> dict[str, Any]:
    """The detection row the last re-detect wrote for ``crop_id`` (re-detect attaches to the record)."""
    return next(d for d in reversed(record.detections) if d['crop_id'] == crop_id)


async def _world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    detections: list[tuple[Any, ...]],
    photo_front: Any,
    record_rows: Record,
) -> tuple[QueryFakeOpenSearch, _Detector, CurationIngestService, str, list[str]]:
    root = servable_root(photo_front.root, monkeypatch)
    photo = photo_front.file('a.jpg', jpeg_bytes())
    fake = make_fake([])
    host = FakeTriton(detections)
    service = make_service(fake, host)
    res = await service.ingest_one(photo, str(root / 'a.jpg'))
    assert res.status == 'success'
    engine = Engine('ok', {})
    engine.read_sizes = True
    service.frame_engine = engine

    async def ready(_service: Any) -> bool:
        return True

    monkeypatch.setattr(engine_detect, 'engine_ready', ready)
    ids = seed_search_from_record(fake, record_rows, res.image_id, str(root / 'a.jpg'), (400, 300))
    return fake, _Detector(engine, host, detections), service, res.image_id, ids


def _req(image_id: str, *, dry_run: bool = False) -> ReprocessRequest:
    return ReprocessRequest(
        targets=ReprocessTargets(image_ids=[image_id]), scopes=['detect'], dry_run=dry_run
    )


def _factory(service: Any) -> Any:
    async def build() -> Any:
        return service

    return build


@pytest.mark.asyncio
async def test_a_proposal_matching_a_locked_item_only_notes_the_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, _triton, service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    docs(fake)[crop_id].update(HUMAN)
    before = copy.deepcopy(docs(fake)[crop_id])

    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))

    detect = resp.scopes[0]
    assert (detect.queued, detect.failed, detect.locked_skipped) == (1, 0, 1)
    assert detect.detail['merged'] == 1
    assert list(docs(fake)) == [crop_id]
    after = docs(fake)[crop_id]
    assert after.pop('proposal_chain') == ['primary:match']
    assert after == before  # class, provenance, holdout: all untouched


@pytest.mark.asyncio
async def test_an_unlocked_machine_item_is_refreshed_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, _triton, service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    docs(fake)[crop_id].update({'class_id': 0, 'class_name': 'gadget'})

    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))

    assert resp.scopes[0].detail['refreshed'] == 1
    assert record_rows.item_ids_of(image_id) == [crop_id]  # same crop_id: refreshed, not duplicated
    assert _written(record_rows, crop_id)['class_name'] == 'widget'


@pytest.mark.asyncio
async def test_a_stale_machine_item_is_deleted_and_a_locked_one_never_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, triton, service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    keep = {**copy.deepcopy(docs(fake)[crop_id]), 'crop_id': 'locked', **HUMAN}
    keep['bbox_norm'] = [0.7, 0.7, 0.9, 0.9]
    docs(fake)['locked'] = keep
    before_locked = copy.deepcopy(keep)
    triton.detections = []  # the detector no longer finds anything

    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))

    detect = resp.scopes[0]
    assert detect.detail['removed'] == 1
    assert list(docs(fake)) == ['locked']
    assert docs(fake)['locked'] == before_locked


@pytest.mark.asyncio
async def test_an_unmatched_proposal_becomes_a_new_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, triton, service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    docs(fake)[crop_id].update(HUMAN)
    triton.detections = [D1, D2]

    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))

    assert resp.scopes[0].detail['created'] == 1
    (new_id,) = (cid for cid in record_rows.item_ids_of(image_id) if cid != crop_id)
    x1, y1, _x2, _y2 = _written(record_rows, new_id)['bbox']
    assert min(x1, y1) > 0.6  # D2's box, far from the first item's
    assert docs(fake)[crop_id]['class_source'] == 'human'  # the person's item is not touched


@pytest.mark.asyncio
async def test_a_moved_unlocked_item_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, _triton, service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    moved = copy.deepcopy(docs(fake)[crop_id])
    moved['crop_id'] = 'moved'
    x1, y1, x2, y2 = moved['bbox_norm']
    moved['bbox_norm'] = [x1 + 0.02, y1 + 0.02, x2 + 0.02, y2 + 0.02]
    docs(fake).clear()
    docs(fake)['moved'] = moved
    written = len(record_rows.detections)

    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))

    assert resp.scopes[0].detail['replaced'] == 1
    assert not docs(fake)  # the moved item is deleted
    assert [d['crop_id'] for d in record_rows.detections[written:]] == [crop_id]  # the new one


@pytest.mark.asyncio
async def test_detect_counts_locked_items_in_the_dry_run_and_runs_no_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, triton, _service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    docs(fake)[crop_id].update(HUMAN)
    calls = triton.calls
    plan = await plan_reprocess(fake, _req(image_id, dry_run=True))
    assert (plan.results[0].selected, plan.results[0].locked_skipped) == (1, 1)
    assert triton.calls == calls


@pytest.mark.asyncio
async def test_an_unservable_stored_path_is_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, triton, service, image_id, _ids = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    servable_root(tmp_path / 'elsewhere', monkeypatch)  # the stored path is now outside every root
    monkeypatch.setenv('OP_SOURCE_ROOT', str(tmp_path / 'elsewhere'))
    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    calls = triton.calls
    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))
    assert (resp.scopes[0].failed, resp.scopes[0].queued) == (1, 0)
    assert triton.calls == calls


@pytest.mark.asyncio
async def test_a_redetect_asks_the_engine_by_key_for_the_detection_and_the_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, detector, service, image_id, (crop_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    docs(fake)[crop_id].update({'class_id': 0, 'class_name': 'gadget'})
    host_calls = detector.host.calls

    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))

    assert resp.scopes[0].detail['refreshed'] == 1
    detect, boxes = detector.engine.calls
    assert detect['plan'].branches == ('detect',)
    assert (boxes['plan'].branches, boxes['boxes']) == (('embed_crops',), 1)
    assert detect['key'] == boxes['key'] == photo_front.calls[0][1][0]
    assert detector.host.calls == host_calls  # no host-side detection
    assert detector.calls == 1
