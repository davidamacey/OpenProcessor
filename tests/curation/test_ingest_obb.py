"""The stage ``obb`` at ingest (plan 34 card J7): the plan carries the obb branch, each rotated box becomes an item
whose box is the upright bounds, with its four corners stored and its class by the model's name, and the photo's
ledger row says what became of the pass.

No GPU: the fake engine of ``tests/curation/engine_fakes.py`` answers the obb tensors the plan asks for, and the
record fake stores the rows the ingest hands to ``attach``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _class_registry_fake import class_entry, registry_doc
from _content_fake import offline_file, offline_files
from _switch_sets import faces_switch

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes, _make_service, adopted_context
from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.processing_choice import ProcessingChoice, resolve_choice
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest_obb_items import obb_items
from src.services.curation.ingest_policy import DetectFilter, IngestPolicy
from src.services.curation.ingest_recipe import IngestRecipe, curation_recipe
from src.services.curation.item_doc import DetectedItem
from src.utils import class_names


if TYPE_CHECKING:
    from _record_fake import Record

OBB = ServedModels.OBB_MODEL
SPEC = wire.ObbSpec(OBB, 1024, 114)
POSE_SPEC = wire.PoseSpec(ServedModels.POSE_MODEL, 320, 114)
LABELS = {0: 'plane', 1: 'large vehicle'}
#: A box turned a quarter past upright: corners (fractions of the photo), upright bounds, score, class id.
PLANE = ((0.5, 0.75, 0.75, 0.5, 0.5, 0.25, 0.25, 0.5), (0.25, 0.25, 0.75, 0.75), 0.9, 0)
TRUCK = ((1.02, 0.6, 0.9, 0.4, 0.8, 0.5, 0.92, 0.7), (0.8, 0.4, 1.0, 0.7), 0.6, 1)

pytestmark = pytest.mark.usefixtures('offline_photos')


def _choice(*stages: str) -> ProcessingChoice:
    return resolve_choice('workspace', stages=set(stages), allowed=faces_switch(True))


def _recipe(*stages: str) -> IngestRecipe:
    return curation_recipe(None, _choice(*stages))


@pytest.fixture(autouse=True)
def _specs(monkeypatch: pytest.MonkeyPatch) -> None:
    async def spec(*_a: Any, **_k: Any) -> wire.ObbSpec:
        return SPEC

    async def pose(*_a: Any, **_k: Any) -> wire.PoseSpec:
        return POSE_SPEC

    monkeypatch.setattr(ingest_gpu_decode, 'obb_spec', spec)
    monkeypatch.setattr(ingest_gpu_decode, 'pose_spec', pose)
    names = {OBB: LABELS, ServedModels.POSE_MODEL: {0: 'person'}}
    monkeypatch.setattr(class_names, 'get_class_names', names.__getitem__)


def _outputs(*rows: tuple[Any, ...]) -> dict[str, Any]:
    return {
        engine_out.OBB_CORNERS: np.array([r[0] for r in rows], np.float32).reshape(-1, 8),
        engine_out.OBB_BOXES: np.array([r[1] for r in rows], np.float32).reshape(-1, 4),
        engine_out.OBB_SCORES: np.array([r[2] for r in rows], np.float32),
        engine_out.OBB_CLASSES: np.array([r[3] for r in rows], np.int32),
    }


# ------------------------------------------------------------------ the plan


def test_the_plan_runs_obb_with_its_spec_between_the_boxes_and_their_vectors() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'pose', 'obb', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, pose=POSE_SPEC, obb=SPEC)
    assert plan.branches == ('detect', 'pose', 'obb', 'embed_crops')
    assert plan.obb == SPEC
    assert plan.crops == 'inline'


def test_an_obb_only_plan_cuts_crops_from_the_upright_bounds() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('obb', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, obb=SPEC)
    assert plan.branches == ('obb', 'embed_crops')
    assert plan.crop_embed == svc.recipe.crop_embed
    assert (plan.crops, plan.embed_classes) == ('inline', None)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_an_obb_stage_with_no_spec_is_refused_not_run_without_one() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'obb')
    with pytest.raises(ValueError, match='obb'):
        ingest_gpu_decode.ingest_engine_plan(svc)


def test_the_rotated_box_model_is_one_of_the_models_a_plan_loads() -> None:
    from src.services.engine_inference import plan_models

    plan = wire.EnginePlan(branches=('pose', 'obb'), pose=POSE_SPEC, obb=SPEC)
    assert plan_models(plan) == (ServedModels.POSE_MODEL, OBB)


# ------------------------------------------------------------------ the answer


def test_a_row_is_an_item_of_its_upright_bounds_with_its_corners_and_its_class_by_name() -> None:
    [plane, truck] = obb_items(_outputs(PLANE, TRUCK), SPEC, 400, 200, det_source=1)
    assert plane.bbox_pixel == pytest.approx((100.0, 50.0, 300.0, 150.0))
    assert plane.extra_fields['obb'] == pytest.approx(PLANE[0])
    assert (plane.proposal_name, plane.detector_class_name) == ('plane', 'plane')
    assert (truck.proposal_name, truck.detector_class_name) == ('large vehicle', 'large_vehicle')
    assert (plane.box_detector, plane.box_detector_version, plane.det_source) == (OBB, None, 1)
    assert plane.class_id is None  # resolved by name later, never from the model's index
    # a corner outside the photo stays outside: only the upright bounds are clamped
    assert truck.extra_fields['obb'][0] == pytest.approx(1.02)


def test_an_answer_whose_outputs_disagree_in_length_is_refused() -> None:
    outputs = _outputs(PLANE, TRUCK)
    outputs[engine_out.OBB_SCORES] = outputs[engine_out.OBB_SCORES][:1]
    with pytest.raises(ValueError, match='shorter'):
        obb_items(outputs, SPEC, 400, 200, det_source=1)


def test_the_engines_answer_to_an_obb_only_plan_has_one_crop_row_per_box() -> None:
    from curation.engine_answer import engine_answer

    svc, *_ = engine_service(None)
    svc.recipe = _recipe('obb', 'embed_crops')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, obb=SPEC)
    answer = engine_answer(plan, 640, 480, rotated=[PLANE, TRUCK])
    assert answer.outputs[engine_out.OBB_CORNERS].shape == (2, 8)
    assert answer.outputs[engine_out.BLUR_SUMS].shape == (3, 3)
    assert engine_out.DET_BOXES not in answer.outputs


# ------------------------------------------------------------------ the ingest


def _service(tmp_path: Any, *stages: str) -> tuple[Any, ...]:
    registry = registry_doc(class_entry(1, 'plane'))
    svc, _frame_engine, engine, sizes = engine_service(tmp_path, registry=registry)
    svc.recipe = _recipe(*stages)
    return svc, engine, sizes


def _ensurer(wanted: list[str]) -> Any:
    async def ensure(pairs: Any) -> dict[str, tuple[int, str]]:
        wanted.extend(name for name, _label in pairs)
        return {name: (100 + i, name) for i, (name, _label) in enumerate(pairs)}

    return ensure


def _obb_rows(record: Record) -> list[dict[str, Any]]:
    return [d for d in record.detections if d.get('obb') is not None]


@pytest.mark.asyncio
async def test_a_stored_photo_has_an_item_with_eight_corner_values_and_a_class_by_name(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, engine, sizes = _service(tmp_path, 'detect', 'obb', 'embed_crops')
    engine.rotated = [PLANE]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=61), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/o.jpg'])

    assert result.summary.successful == 1
    [call] = engine.calls
    assert call['plan'].obb == SPEC
    [row] = _obb_rows(record_rows)
    assert row['obb'] == pytest.approx(PLANE[0])
    assert len(row['obb']) == 8
    assert row['bbox'] == pytest.approx(list(PLANE[1]))
    assert (row['class_name'], row['class_id'], row['proposal_name']) == ('plane', 1, 'plane')
    assert len(record_rows.detections) == 2  # the detector's box and the rotated one
    assert ('detector', OBB, '') in record_rows.analysers
    assert len(record_rows.vectors_of('item_space')) == 2
    assert [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'obb'] == [('done', None)]


@pytest.mark.asyncio
async def test_each_box_reads_its_own_crop_row_detector_then_pose_then_rotated(
    tmp_path: Any, record_rows: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's crop list is the detectors' boxes, the people, then the rotated boxes; the classifier's answer
    per crop row shows which row each stored box was given."""
    from src.services.curation import ingest_classify_items

    async def classify(*_a: Any, **_k: Any) -> wire.CropClassifySpec:
        return wire.CropClassifySpec(
            ServedModels.CLASSIFY_MODEL, 224, 32, 'center_crop_antialias', 1
        )

    monkeypatch.setattr(ingest_gpu_decode, 'classify_spec', classify)
    monkeypatch.setattr(ingest_classify_items, 'get_class_names', lambda _m: {0: 'plane'})
    svc, engine, sizes = _service(tmp_path, 'detect', 'pose', 'obb', 'classify')
    engine.rotated = [PLANE, TRUCK]
    engine.classified = [(0, 0.81), (0, 0.82), (0, 0.83), (0, 0.84)]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=62), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/m.jpg'])

    assert result.summary.successful == 1
    confidence = {}
    for crop_id, rows in record_rows.opinions.items():
        [row] = [r for r in rows if r['source'] == 'classifier']
        confidence[crop_id] = row['confidence']
    by_box = {
        ('obb' if d.get('obb') else 'pose' if d.get('keypoints') else 'detect', d['confidence']):
        confidence[d['crop_id']]
        for d in record_rows.detections
    }  # fmt: skip
    assert [round(v, 2) for _k, v in sorted(by_box.items(), key=lambda kv: kv[1])] == [
        0.81, 0.82, 0.83, 0.84,
    ]  # fmt: skip
    assert [k for k, _v in sorted(by_box.items(), key=lambda kv: kv[1])] == [
        ('detect', pytest.approx(0.9)),
        ('pose', pytest.approx(0.8)),
        ('obb', pytest.approx(0.9)),
        ('obb', pytest.approx(0.6)),
    ]


@pytest.mark.asyncio
async def test_a_photo_stored_with_obb_off_says_stage_off_and_has_no_corners(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, engine, sizes = _service(tmp_path, 'detect')
    photo = register(sizes, _jpeg_bytes((640, 480), seed=63), (640, 480))
    await svc.ingest_batch(offline_files([photo]), ['/x/q.jpg'])
    assert not engine.calls[0]['plan'].runs('obb')
    assert not _obb_rows(record_rows)
    rows = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'obb']
    assert rows == [('skipped', 'stage_off')]


@pytest.mark.asyncio
async def test_a_photo_an_import_stores_while_obb_is_on_waits_for_an_obb_run(
    record_rows: Record,
) -> None:
    svc, _ = _make_service(detections=[])
    svc.recipe = _recipe('detect', 'obb', 'embed_crops')
    item = DetectedItem((40.0, 40.0, 90.0, 90.0), 0.9, class_name='widget')
    item.box_detector, item.box_detector_version = 'primary_end2end', '1'
    ctx = await adopted_context(
        svc, offline_file(_jpeg_bytes(seed=64)), '/x/i.jpg', 'import', [item]
    )
    outcome = await svc.index_items(ctx, [item])
    assert outcome.result.status == 'success'
    rows = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'obb']
    assert rows == [('pending', None)]


# ------------------------------------------------------------------ the rules a detector's items follow


@pytest.mark.asyncio
async def test_two_rows_for_one_upright_box_store_the_best_one_and_a_retry_does_too(
    tmp_path: Any, record_rows: Record
) -> None:
    """A one-to-one head answers (anchor, class) pairs, so one object scored under two classes is two rows with one
    box, and one object id: the same rule as the detector's readings keeps the best score."""
    svc, engine, sizes = _service(tmp_path, 'obb', 'embed_crops')
    engine.rotated = [(*PLANE[:2], 0.4, 1), PLANE]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=65), (640, 480))
    first = await svc.ingest_batch(offline_files([photo]), ['/x/t.jpg'])
    again = await svc.ingest_batch(offline_files([photo]), ['/x/t.jpg'])

    assert first.summary.successful == 1
    assert again.summary.failed == 0
    [row] = _obb_rows(record_rows)
    assert (row['class_name'], row['confidence']) == ('plane', pytest.approx(0.9))
    assert len(record_rows.vectors_of('item_space')) == 1


@pytest.mark.asyncio
async def test_a_class_number_the_labels_give_no_name_fails_the_photo_and_names_no_class(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, engine, sizes = _service(tmp_path, 'obb')
    engine.rotated = [(*PLANE[:2], 0.9, 12)]
    wanted: list[str] = []
    svc.class_ensurer = _ensurer(wanted)
    photo = register(sizes, _jpeg_bytes((640, 480), seed=66), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/n.jpg'])

    assert result.summary.failed == 1
    [one] = result.results
    assert 'no name for class 12' in (one.error or '')
    assert (wanted, record_rows.detections) == ([], [])


@pytest.mark.asyncio
async def test_the_projects_detect_filter_applies_to_rotated_boxes_as_to_the_detectors(
    tmp_path: Any, record_rows: Record
) -> None:
    """A filtered box is not stored and adds no class."""
    svc, engine, sizes = _service(tmp_path, 'detect', 'obb', 'embed_crops')
    svc.policy = IngestPolicy(detect=DetectFilter(exclude_classes=['large vehicle']))
    engine.rotated = [PLANE, TRUCK]
    wanted: list[str] = []
    svc.class_ensurer = _ensurer(wanted)
    photo = register(sizes, _jpeg_bytes((640, 480), seed=67), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/f.jpg'])

    [one] = result.results
    assert (one.status, one.n_filtered) == ('success', 1)
    assert [d['proposal_name'] for d in _obb_rows(record_rows)] == ['plane']
    assert wanted == []
    assert len(record_rows.vectors_of('item_space')) == 2  # the detector's box and the plane


@pytest.mark.asyncio
async def test_a_photo_the_model_finds_nothing_in_is_stored_and_says_obb_ran(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, engine, sizes = _service(tmp_path, 'detect', 'obb')
    engine.rotated = []
    photo = register(sizes, _jpeg_bytes((640, 480), seed=68), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/e.jpg'])

    assert result.summary.successful == 1
    assert [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'obb'] == [('done', None)]
    assert ('detector', OBB, '') in record_rows.analysers


# ------------------------------------------------------------------ the model


@pytest.mark.asyncio
async def test_an_obb_model_that_is_not_installed_refuses_the_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.curation import stage_model

    monkeypatch.setattr(stage_model, '_installed', lambda _stage: False)
    with pytest.raises(RequestRejectedError) as err:
        await stage_model.require_stage_model('obb')
    detail = err.value.detail
    assert (err.value.status_code, detail['reason'], detail['stage']) == (
        409,
        'model_missing',
        'obb',
    )


@pytest.mark.parametrize(('labels', 'installed'), [({}, False), ({0: 'plane'}, True)])
def test_the_obb_model_needs_its_label_names_like_the_classifier(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    labels: dict[int, str],
    installed: bool,
) -> None:
    """A rotated-box model with no ``labels.txt`` would name its items by number."""
    from src.services.curation import stage_model

    monkeypatch.setattr(stage_model, 'resolve_load_dir', lambda _root, _name: tmp_path)
    monkeypatch.setattr(stage_model, 'existing_versions', lambda _d: [1])
    monkeypatch.setattr(stage_model, 'is_native_model', lambda _d: True)
    monkeypatch.setattr(stage_model, 'get_class_names', lambda _n: labels)
    assert stage_model._installed('obb') is installed


@pytest.mark.asyncio
async def test_the_spec_is_the_model_at_the_size_it_serves_with_the_head_s_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.domain.suppression import TOPK_DEFAULT_CONF, SuppressionSettings
    from src.services import engine_obb

    async def served(name: str, _may_load: Any = None) -> Any:
        assert name == OBB
        return SimpleNamespace(input_size=1024)

    monkeypatch.setattr(engine_obb, 'served_input', served)
    spec = await engine_obb.obb_spec()
    assert (spec.model, spec.input_size) == (OBB, 1024)
    assert spec.suppression == SuppressionSettings(conf=TOPK_DEFAULT_CONF)


@pytest.mark.asyncio
async def test_a_held_back_load_is_the_engine_being_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services import engine_obb
    from src.services.models.card_claim import CardClaimedError
    from src.utils.upstream_errors import UpstreamError

    async def served(_name: str, _may_load: Any = None) -> Any:
        raise CardClaimedError(OBB)

    monkeypatch.setattr(engine_obb, 'served_input', served)
    with pytest.raises(UpstreamError) as err:
        await engine_obb.obb_spec()
    assert err.value.reason == 'engine_unavailable'
