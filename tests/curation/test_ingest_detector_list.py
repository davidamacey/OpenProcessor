"""Ingest sends the project's detector list to the frame engine and keeps every detector's boxes.

The engine answers all detectors' boxes in one list (``det_source`` names the detector of each
box, ``det_letterbox`` its letterbox). Every box becomes an item of the detector that gave it;
nothing is matched between detectors. The fake engine of ``engine_fakes`` answers by the plan.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _class_registry_fake import registry_doc
from _content_fake import offline_files

from curation.class_by_name_common import GAPPED, MODEL_NAMES, write_model_labels
from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes, bound_recipe
from src.config import DetectionProfile
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.suppression import SuppressionSettings
from src.routers.curation._common_models import batch_response
from src.services.curation import ingest_gpu_decode
from src.services.curation.engine_detect import detect_file
from src.services.curation.ingest_detect import WholeImageDetector
from src.services.curation.ingest_detector_items import (
    DetectorSourceError,
    decode_detector_answer,
    detector_errors,
    detector_identity,
    items_for_detectors,
)
from src.services.curation.ingest_models import (
    BatchIngestResult,
    DetectorError,
    IngestResult,
    IngestSummary,
)
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record

    from src.services.classes.registry import RegistryDoc


pytestmark = pytest.mark.usefixtures('offline_photos')

SIZE = (640, 480)


@pytest.fixture(autouse=True)
def _fresh_ready_cache() -> Any:
    ingest_gpu_decode._READY.clear()
    yield
    ingest_gpu_decode._READY.clear()


def _detectors_of(record: Record) -> list[tuple[str, str]]:
    """The ``(name, version)`` of the detector analyser each stored detection names, sorted."""
    by_id = {
        analyser: (name, version) for (_kind, name, version), analyser in record.analysers.items()
    }
    return sorted(by_id[d['analyser_id']] for d in record.detections)


def _later(model: str, *, version: str = '2', input_size: int = 320, **fields: Any) -> Any:
    return DetectionProfile(
        name='secondary',
        detector_model=model,
        detector_version=version,
        input_size=input_size,
        **fields,
    )


def _rows(*rows: tuple[float, float, float, float, float, int]) -> np.ndarray:
    return np.array(rows, np.float32)


def test_one_detector_gives_today_plan_and_three_give_two_later_entries(tmp_path: Path) -> None:
    one, *_ = engine_service(tmp_path)
    assert ingest_gpu_decode.ingest_engine_plan(one).more_detectors == ()
    assert 'more_detectors' not in json.loads(ingest_gpu_decode.ingest_engine_plan(one).to_json())

    three, *_ = engine_service(
        tmp_path,
        later_profiles=(
            _later('later_a', input_size=640, confidence_floor=0.3),
            _later('later_b', version='3'),
        ),
    )
    plan = ingest_gpu_decode.ingest_engine_plan(three)
    assert plan.more_detectors == (
        wire.ExtraDetectorSpec('later_a', 640, 114),
        wire.ExtraDetectorSpec('later_b', 320, 114),
    )
    assert plan.detector == wire.DetectorSpec('primary_end2end', 320, 114)


def test_each_detectors_stored_suppression_goes_into_the_plan_and_the_rest_ask_nothing(
    tmp_path: Path,
) -> None:
    svc, *_ = engine_service(tmp_path, later_profiles=(_later('later_a'), _later('later_b')))
    svc.suppression = {
        'primary_end2end': SuppressionSettings(conf=0.4, agnostic=True),
        'later_b': SuppressionSettings(iou=0.5, max_det=20),
    }
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert plan.detector is not None
    assert plan.detector.suppression == SuppressionSettings(conf=0.4, agnostic=True)
    assert [d.suppression for d in plan.more_detectors] == [
        SuppressionSettings(),
        SuppressionSettings(iou=0.5, max_det=20),
    ]
    sent = json.loads(plan.to_json())
    assert sent['detector']['suppression'] == {'conf': 0.4, 'agnostic': True}
    assert 'suppression' not in sent['more_detectors'][0]
    assert sent['more_detectors'][1]['suppression'] == {'iou': 0.5, 'max_det': 20}


def test_a_later_entry_carries_its_own_class_ids_for_the_policy_class_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    (tmp_path / 'main.txt').write_text('gadget\nwidget\ngizmo\n')
    (tmp_path / 'later.txt').write_text('gizmo\nthing\nwidget\n')
    svc, *_ = engine_service(
        tmp_path, later_profiles=(_later('later_a', labels_path=str(tmp_path / 'later.txt')),)
    )
    svc.profile = dataclasses.replace(svc.profile, labels_path=str(tmp_path / 'main.txt'))
    svc.policy = IngestPolicy(embedding=EmbeddingPolicy(mode='selected', classes=['widget']))
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert plan.embed_classes == frozenset({1})
    [later] = plan.more_detectors
    assert later.embed_classes == frozenset({2})  # the same name, the later model's own index


def test_a_plan_without_crop_vectors_gives_a_later_entry_no_class_ids(tmp_path: Path) -> None:
    svc, *_ = engine_service(tmp_path, later_profiles=(_later('later_a'),))
    svc.recipe = bound_recipe('embed_crops')
    [later] = ingest_gpu_decode.ingest_engine_plan(svc).more_detectors
    assert later.embed_classes is None


def test_a_later_fill_that_is_not_one_grey_refuses_the_plan_by_name(tmp_path: Path) -> None:
    svc, *_ = engine_service(
        tmp_path, later_profiles=(_later('later_a', letterbox_fill=(114, 114, 0)),)
    )
    with pytest.raises(ingest_gpu_decode.LaterDetectorFillError, match='later_a'):
        ingest_gpu_decode.ingest_engine_plan(svc)
    ingest_gpu_decode.require_engine_stage(svc)  # the main fill is fine: the engine takes it


@pytest.mark.asyncio
async def test_every_detector_keeps_its_boxes_and_equal_boxes_give_two_objects(
    tmp_path: Path, record_rows: Record
) -> None:
    svc, frame_engine, engine, sizes = engine_service(
        tmp_path, later_profiles=(_later('later_a'), _later('later_b', version='3'))
    )
    engine.detections = _rows(
        (16, 56, 192, 200, 0.9, 1),  # the main detector
        (16, 56, 192, 200, 0.8, 0),  # later_a: the very same box
        (16, 56, 192, 200, 0.7, 0),  # later_b: the same box again
    )
    engine.det_source = np.array([0, 1, 2], np.int32)
    photo = register(sizes, _jpeg_bytes(SIZE, seed=31), SIZE)
    result = await svc.ingest_batch(offline_files([photo]), ['/x/d.jpg'])
    assert result.summary.successful == 1
    assert len(record_rows.detections) == 3  # nothing matched, nothing dropped
    assert len(record_rows.items) == 3
    assert len({d['crop_id'] for d in record_rows.detections}) == 3
    assert _detectors_of(record_rows) == [
        ('later_a', '2'),
        ('later_b', '3'),
        ('primary_end2end', '1'),
    ]
    assert len({d['analyser_id'] for d in record_rows.detections}) == 3
    assert frame_engine.calls == []
    assert frame_engine.loaded == [
        'primary_end2end',
        'later_a',
        'later_b',
        'pe_image_encoder',
        'pe_crop_encoder',
    ]


@pytest.mark.asyncio
async def test_a_later_detector_with_another_input_size_lands_through_its_own_letterbox(
    tmp_path: Path, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(
        tmp_path, later_profiles=(_later('later_a', input_size=640),)
    )
    # 640x480 on the 320 canvas: scale .5, pad_y 40; on the 640 canvas: scale 1, pad_y 80
    engine.detections = _rows((16, 56, 192, 200, 0.9, 1), (100, 180, 300, 380, 0.8, 0))
    engine.det_source = np.array([0, 1], np.int32)
    photo = register(sizes, _jpeg_bytes(SIZE, seed=32), SIZE)
    await svc.ingest_batch(offline_files([photo]), ['/x/c.jpg'])
    by_id = {analyser: name for (_kind, name, _v), analyser in record_rows.analysers.items()}
    by_detector = {by_id[d['analyser_id']]: d['bbox'] for d in record_rows.detections}
    assert by_detector['primary_end2end'] == pytest.approx(
        [32 / 640, 32 / 480, 384 / 640, 320 / 480]
    )
    assert by_detector['later_a'] == pytest.approx([100 / 640, 100 / 480, 300 / 640, 300 / 480])


@pytest.mark.asyncio
async def test_a_failed_later_detector_gives_the_others_boxes_and_the_error(
    tmp_path: Path, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(
        tmp_path, later_profiles=(_later('later_a'), _later('later_b', version='3'))
    )
    engine.detections = _rows((16, 56, 192, 200, 0.9, 1), (30, 60, 100, 150, 0.8, 0))
    engine.det_source = np.array([0, 2], np.int32)
    engine.detector_errors = [{'detector': 1, 'error': 'out of memory'}]
    photo = register(sizes, _jpeg_bytes(SIZE, seed=33), SIZE)
    result = await svc.ingest_batch(offline_files([photo]), ['/x/e.jpg'])
    [one] = result.results
    assert one.status == 'success'
    assert one.detector_errors == [
        DetectorError(detector=1, model='later_a', error='out of memory')
    ]
    assert result.summary.detector_failures == 1
    assert [name for name, _version in _detectors_of(record_rows)] == ['later_b', 'primary_end2end']


@pytest.mark.asyncio
async def test_a_box_the_detector_answers_under_two_classes_is_stored_once(
    tmp_path: Path, record_rows: Record
) -> None:
    """A one-to-one head answers the best (anchor, class) pairs, so one box can come back twice."""
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    engine.detections = _rows((16, 56, 192, 200, 0.6, 1), (16, 56, 192, 200, 0.4, 0))
    engine.det_source = np.array([0, 0], np.int32)
    photo = register(sizes, _jpeg_bytes(SIZE, seed=35), SIZE)
    result = await svc.ingest_batch(offline_files([photo]), ['/x/two.jpg'])
    [one] = result.results
    assert (one.status, one.n_crops, one.n_filtered) == ('success', 1, 0)
    assert len(record_rows.detections) == 1


@pytest.mark.asyncio
async def test_detect_file_sends_the_detector_list_and_reports_a_failed_one(
    tmp_path: Path,
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(
        tmp_path, later_profiles=(_later('later_a'),)
    )
    engine.detections = _rows((16, 56, 192, 200, 0.9, 1))
    engine.detector_errors = [{'detector': 1, 'error': 'boom'}]
    photo = register(sizes, _jpeg_bytes(SIZE, seed=34), SIZE)
    [file] = offline_files([photo])
    found = await detect_file(svc, file)
    [call] = engine.calls
    assert [e.model for e in call['plan'].more_detectors] == ['later_a']
    assert call['plan'].embed_classes is None
    assert [i.box_detector for i in found.items] == ['primary_end2end']
    assert found.detector_errors == [DetectorError(detector=1, model='later_a', error='boom')]


def _answer(source: list[int], **extra: Any) -> dict[str, Any]:
    n = len(source)
    return {
        engine_out.DET_BOXES: np.tile(np.array([10.0, 10.0, 50.0, 50.0]), (n, 1)),
        engine_out.DET_SCORES: np.full(n, 0.8, np.float32),
        engine_out.DET_CLASSES: np.full(n, 2, np.int32),
        engine_out.DET_SOURCE: np.array(source, np.int32),
        engine_out.LETTERBOX: np.array([1.0, 0.0, 0.0]),
        engine_out.DET_LETTERBOX: np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        engine_out.DETECTOR_ERRORS: [b'[]'],
        **extra,
    }


def _detectors(
    registry: RegistryDoc, labels: str, *, later: dict[str, Any]
) -> tuple[WholeImageDetector, WholeImageDetector]:
    main = DetectionProfile(
        name='item', detector_model='prim', assigns_class=True, labels_path=labels
    )
    sec = DetectionProfile(name='secondary', detector_model='sec', labels_path=labels, **later)
    return (
        WholeImageDetector(registry=registry, profile=main),
        WholeImageDetector(registry=registry, profile=sec),
    )


def test_a_later_detectors_class_is_the_registry_class_named_like_the_model_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    assert MODEL_NAMES[2] == 'delta'
    registry = registry_doc(*GAPPED)  # registry ids 0, 1, 3 for the model's indices 0, 1, 2
    detectors = _detectors(registry, labels, later={'assigns_class': True})
    main, later = items_for_detectors(_answer([0, 1]), detectors)
    assert (main.class_id, main.class_name, main.class_source) == (3, 'delta', 'item_model')
    assert (later.class_id, later.class_name, later.class_source) == (3, 'delta', 'secondary_model')
    assert (later.det_source, later.box_detector, later.box_detector_version) == (1, 'sec', '1')
    assert later.bbox_pixel == (20.0, 20.0, 100.0, 100.0)  # its own letterbox row: scale .5


def test_an_unnamed_index_leaves_a_later_detectors_class_unset_and_low_conf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    detectors = _detectors(registry_doc(*GAPPED[:2]), labels, later={'assigns_class': True})
    _main, later = items_for_detectors(_answer([0, 1]), detectors)
    assert (later.class_id, later.class_name) == (None, None)
    assert later.class_source == 'secondary_low_conf'


def test_a_later_detector_that_assigns_no_class_gives_a_secondary_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    detectors = _detectors(registry_doc(*GAPPED), labels, later={})
    _main, later = items_for_detectors(_answer([0, 1]), detectors)
    assert later.class_source == 'secondary_proposal'
    assert later.proposal_name == 'delta'
    assert later.class_id is None


def test_items_come_back_in_the_answers_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    detectors = _detectors(registry_doc(*GAPPED), labels, later={})
    items = items_for_detectors(_answer([0, 1, 0, 1]), detectors)
    assert [i.det_source for i in items] == [0, 1, 0, 1]


def test_a_box_of_a_detector_the_plan_did_not_carry_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    detectors = _detectors(registry_doc(*GAPPED), labels, later={})
    with pytest.raises(DetectorSourceError, match='detector \\[2\\]'):
        items_for_detectors(_answer([0, 2]), detectors)


def test_the_errors_name_each_failed_detector_by_index_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    detectors = _detectors(registry_doc(*GAPPED), labels, later={})
    failed = [{'detector': 1, 'error': 'a'}, {'detector': 1, 'error': 'b'}]
    out = {engine_out.DETECTOR_ERRORS: [json.dumps(failed).encode()]}
    assert detector_errors(out, detectors) == [
        DetectorError(detector=1, model='sec', error='a'),
        DetectorError(detector=1, model='sec', error='b'),
    ]
    assert detector_errors({engine_out.DETECTOR_ERRORS: [b'[]']}, detectors) == []


def test_one_call_reads_the_items_and_the_errors_of_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = write_model_labels(tmp_path, monkeypatch)
    detectors = _detectors(registry_doc(*GAPPED), labels, later={})
    failed = [{'detector': 1, 'error': 'a'}]
    out = {**_answer([0, 1]), engine_out.DETECTOR_ERRORS: [json.dumps(failed).encode()]}
    items, errors = decode_detector_answer(out, detectors)
    assert [i.det_source for i in items] == [0, 1]
    assert errors == [DetectorError(detector=1, model='sec', error='a')]


def test_the_batch_answer_carries_the_error_list_and_sums_the_failures() -> None:
    failed = DetectorError(detector=2, model='later_b', error='timeout')
    result = BatchIngestResult(
        status='success',
        summary=IngestSummary(successful=2, detector_failures=1),
        results=[
            IngestResult(status='success', image_path='/a.jpg', detector_errors=[failed]),
            IngestResult(status='success', image_path='/b.jpg'),
        ],
    )
    answer = batch_response(result, [])
    assert answer.summary.detector_failures == 1
    assert [r.detector_errors for r in answer.results] == [[failed], []]
    assert answer.results[0].model_dump()['detector_errors'] == [
        {'detector': 2, 'model': 'later_b', 'error': 'timeout'}
    ]


def test_detector_identity_is_the_stored_model_and_version_or_the_profile_name() -> None:
    named = DetectionProfile(name='vehicles', detector_model='yolo26_s', detector_version='3')
    assert detector_identity(named) == ('yolo26_s', '3')
    assert detector_identity(DetectionProfile(name='vehicles')) == ('vehicles', '1')
