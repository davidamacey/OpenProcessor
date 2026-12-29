"""The stage ``pose`` at ingest (plan 13 card VC5, section 4.6): the plan carries the pose branch, each person the
pose model found becomes an item with its key points, its class by name and its crop vector, and the photo's ledger
row says what became of the pass.

No GPU: the fake engine of ``tests/curation/engine_fakes.py`` answers the pose tensors the plan asks for, and the
record fake stores the rows the ingest hands to ``attach``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _content_fake import offline_files
from _switch_sets import faces_switch

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes
from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.processing_choice import ProcessingChoice, resolve_choice
from src.services.curation import engine_detect, ingest_gpu_decode, ingest_pose_items
from src.services.curation.ingest_policy import DetectFilter, IngestPolicy
from src.services.curation.ingest_pose_items import pose_items
from src.services.curation.ingest_recipe import IngestRecipe, curation_recipe


if TYPE_CHECKING:
    from _record_fake import Record

POSE = ServedModels.POSE_MODEL
SPEC = wire.PoseSpec(POSE, 320, 114)
PERSON = ((0.25, 0.25, 0.75, 0.5), 0.8, 0, [0.4, 0.3, 0.9, 0.6, 0.45, 0.2])
"""A box (fractions of the photo), a score, a class id and two key points as ``x, y, visibility``."""

pytestmark = pytest.mark.usefixtures('offline_photos')


def _choice(*stages: str) -> ProcessingChoice:
    return resolve_choice('workspace', stages=set(stages), allowed=faces_switch(True))


def _recipe(*stages: str) -> IngestRecipe:
    return curation_recipe(None, _choice(*stages))


@pytest.fixture(autouse=True)
def _pose_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    async def spec(*_a: Any, **_k: Any) -> wire.PoseSpec:
        return SPEC

    monkeypatch.setattr(ingest_gpu_decode, 'pose_spec', spec)
    monkeypatch.setattr(ingest_pose_items, 'resolve_class_name', lambda _m, _i: 'person')


def test_the_plan_runs_pose_with_its_spec_when_the_choice_does() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'pose', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, pose=SPEC)
    assert plan.branches == ('detect', 'pose', 'embed_crops')
    assert plan.pose == SPEC
    assert plan.crops == 'inline'  # the crop list is the detector's boxes then the pose boxes


def test_a_pose_only_plan_cuts_crops_from_the_people_so_each_has_a_crop_and_a_blur_row() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('pose')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, pose=SPEC)
    assert plan.branches == ('pose',)
    assert plan.crops == 'inline'
    assert plan.embed_classes is None
    assert plan.more_detectors == ()
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_a_pose_only_plan_asks_for_the_crop_vectors_the_choice_runs() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('pose', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, pose=SPEC)
    assert plan.branches == ('pose', 'embed_crops')
    assert plan.crop_embed == svc.recipe.crop_embed
    assert (plan.crops, plan.embed_classes) == ('inline', None)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_a_plan_with_neither_detect_nor_pose_cuts_no_crops() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('embed_frame')
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert (plan.crops, plan.crop_embed) == ('none', None)


def test_a_plan_with_no_pose_stage_carries_no_pose_spec() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert plan.pose is None
    assert 'pose' not in plan.branches


def test_a_pose_stage_with_no_spec_is_refused_not_run_without_one() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'pose')
    with pytest.raises(ValueError, match='pose'):
        ingest_gpu_decode.ingest_engine_plan(svc)


def test_a_pose_row_is_an_item_of_its_own_class_by_name_with_its_key_points() -> None:
    outputs = {
        engine_out.POSE_BOXES: np.array([PERSON[0]], np.float32),
        engine_out.POSE_KEYPOINTS: np.array([PERSON[3]], np.float32),
        engine_out.POSE_SCORES: np.array([PERSON[1]], np.float32),
        engine_out.POSE_CLASSES: np.array([PERSON[2]], np.int32),
    }
    [item] = pose_items(outputs, SPEC, 400, 200, det_source=1)
    assert item.bbox_pixel == pytest.approx((100.0, 50.0, 300.0, 100.0))
    assert item.proposal_name == 'person'
    assert item.detector_class_name == 'person'
    assert (item.box_detector, item.box_detector_version, item.det_source) == (POSE, None, 1)
    assert (
        item.class_id is None
    )  # the class is resolved by name later, never from the model's index
    assert item.extra_fields['keypoints'] == pytest.approx(PERSON[3])


@pytest.mark.asyncio
async def test_a_photo_stored_with_pose_on_has_a_person_item_with_key_points_and_a_crop_vector(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    svc.recipe = _recipe('detect', 'pose', 'embed_crops', 'embed_frame')
    engine.poses = [PERSON]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=31), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/p.jpg'])

    assert result.summary.successful == 1
    [call] = engine.calls
    assert call['plan'].runs('pose')
    assert call['plan'].pose == SPEC
    keyed = [d for d in record_rows.detections if d.get('keypoints') is not None]
    [pose] = keyed
    assert pose['keypoints'] == pytest.approx(PERSON[3])
    assert len(record_rows.detections) == 2  # the detector's box and the person
    assert pose['analyser_id'] != next(
        d['analyser_id'] for d in record_rows.detections if d is not pose
    )
    assert ('detector', POSE, '') in record_rows.analysers
    # both items got a crop vector from the one decode
    assert len(record_rows.vectors_of('item_space')) == 2
    ledger = {e.kind: (e.state, e.reason) for e in record_rows.ledger if e.kind == 'pose'}
    assert ledger == {'pose': ('done', None)}


@pytest.mark.asyncio
async def test_two_rows_for_one_person_box_store_the_best_one(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    svc.recipe = _recipe('pose', 'embed_crops')
    engine.poses = [(PERSON[0], 0.4, *PERSON[2:]), PERSON]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=34), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/t.jpg'])

    assert result.summary.successful == 1
    [pose] = record_rows.detections
    assert pose['confidence'] == pytest.approx(PERSON[1])


@pytest.mark.asyncio
async def test_the_projects_detect_filter_applies_to_the_pose_models_people(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    svc.recipe = _recipe('detect', 'pose')
    svc.policy = IngestPolicy(detect=DetectFilter(exclude_classes=['person']))
    engine.poses = [PERSON]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=35), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/f.jpg'])

    [one] = result.results
    assert (one.status, one.n_filtered) == ('success', 1)
    assert [d for d in record_rows.detections if d.get('keypoints') is not None] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('stages', [('detect', 'pose'), ('pose',)])
async def test_a_photo_with_nobody_in_it_is_stored_and_says_pose_ran(
    tmp_path: Any, record_rows: Record, stages: tuple[str, ...]
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    svc.recipe = _recipe(*stages)
    engine.poses = []
    photo = register(sizes, _jpeg_bytes((640, 480), seed=36), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/e.jpg'])

    assert result.summary.successful == 1
    assert [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'pose'] == [('done', None)]
    assert ('detector', POSE, '') in record_rows.analysers


@pytest.mark.asyncio
async def test_a_pose_run_over_a_stored_photo_with_nobody_in_it_finds_no_person(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``pose`` reprocess scope reads the answer through the same rows as ingest."""
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    svc.recipe = _recipe('pose')
    engine.poses = []
    monkeypatch.setattr(engine_detect, 'pose_spec', ingest_gpu_decode.pose_spec)
    photo = register(sizes, _jpeg_bytes((640, 480), seed=37), (640, 480))
    [file] = offline_files([photo])

    found = await engine_detect.pose_file(svc, file, 'a' * 32)

    assert found.items == []
    assert found.origin.model == POSE


@pytest.mark.asyncio
async def test_a_photo_stored_with_pose_on_and_detect_off_has_its_person_crop_and_blur_from_one_decode(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    svc.recipe = _recipe('pose')
    engine.poses = [PERSON]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=33), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/r.jpg'])

    assert result.summary.successful == 1
    [call] = engine.calls
    assert call['plan'].branches == ('pose',)
    assert call['plan'].crops == 'inline'
    assert call['derived'].crops, 'the engine writes the crop file of each person'
    [pose] = [d for d in record_rows.detections if d.get('keypoints') is not None]
    assert pose['keypoints'] == pytest.approx(PERSON[3])
    assert len(record_rows.detections) == 1  # no detector: only the person
    # the blur of the person's crop is the engine's, not the zero row an absent answer left
    assert (pose['blur_full_var'], pose['blur_lap_var']) == (5.0, 2.0)
    assert (pose['exposure_dark'], pose['exposure_bright']) == (0.3, 0.1)


def test_the_engines_answer_to_a_pose_only_plan_has_one_crop_row_per_person_and_no_detections() -> (
    None
):
    from curation.engine_answer import engine_answer

    svc, *_ = engine_service(None)
    svc.recipe = _recipe('pose', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, pose=SPEC)
    answer = engine_answer(plan, 640, 480, poses=[PERSON, PERSON])
    assert answer.outputs[engine_out.BLUR_SUMS].shape == (3, 3)
    assert answer.outputs[engine_out.CROP_EMBEDDINGS].shape[0] == 2
    assert len(answer.outputs[engine_out.CROP_JPEGS]) == 2
    assert engine_out.DET_BOXES not in answer.outputs


@pytest.mark.asyncio
async def test_a_photo_stored_with_pose_off_says_stage_off_in_its_ledger_and_has_no_key_points(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    photo = register(sizes, _jpeg_bytes((640, 480), seed=32), (640, 480))
    await svc.ingest_batch(offline_files([photo]), ['/x/q.jpg'])
    assert not engine.calls[0]['plan'].runs('pose')
    assert all(d.get('keypoints') is None for d in record_rows.detections)
    rows = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'pose']
    assert rows == [('skipped', 'stage_off')]


@pytest.mark.asyncio
async def test_a_pose_model_that_is_not_installed_refuses_the_choice_at_ingest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.curation import stage_model

    monkeypatch.setattr(stage_model, '_installed', lambda _stage: False)
    with pytest.raises(RequestRejectedError) as err:
        await stage_model.require_stage_model('pose')
    assert err.value.status_code == 409
    detail = err.value.detail
    assert (detail['error'], detail['reason'], detail['stage']) == (
        'processing_invalid',
        'model_missing',
        'pose',
    )


@pytest.mark.asyncio
async def test_an_installed_pose_model_lets_the_choice_through(  # smoke: an installed pose model lets the choice through
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import stage_model

    monkeypatch.setattr(stage_model, '_installed', lambda _stage: True)
    await stage_model.require_stage_model('pose')


@pytest.mark.asyncio
async def test_a_photo_a_dataset_import_stores_while_pose_is_on_waits_for_a_pose_run(
    record_rows: Record,
) -> None:
    """The import path hands ``index_items`` boxes of its own and runs no pose model: the new photo's ``pose`` row is
    ``pending``, which the ``analysis_pending`` selector of the pose reprocess finds, not absent and not ``done``."""
    from _content_fake import offline_file

    from curation.ingest_fakes import _make_service, adopted_context
    from src.services.curation.item_doc import DetectedItem

    svc, _ = _make_service(detections=[])
    svc.recipe = _recipe('detect', 'pose', 'embed_crops')
    item = DetectedItem((40.0, 40.0, 90.0, 90.0), 0.9, class_name='widget')
    item.box_detector, item.box_detector_version = 'primary_end2end', '1'
    ctx = await adopted_context(
        svc, offline_file(_jpeg_bytes(seed=41)), '/x/i.jpg', 'import', [item]
    )
    assert ctx.created is True
    outcome = await svc.index_items(ctx, [item])
    assert outcome.result.status == 'success'
    rows = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'pose']
    assert rows == [('pending', None)]
