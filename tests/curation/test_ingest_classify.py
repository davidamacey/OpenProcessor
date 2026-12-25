"""The stage ``classify`` at ingest (plan 34 card J5): the plan carries the classify branch, each detected
object's answer is stored as the classifier's opinion, and the classifier's name becomes an object's class only when it
is one of the project's classes. Otherwise it is kept as a suggestion and the detector's or a person's class stays.

No GPU: the fake engine of ``tests/curation/engine_fakes.py`` answers the classify tensors the plan asks for, and the
record fake keeps the rows the ingest hands to ``attach``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _content_fake import offline_files
from _switch_sets import faces_switch

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import FakeClassRegistry, _FakeClassEntry, _jpeg_bytes
from src.config.settings import ServedModels
from src.domain import (
    claim_builders as cb,
    frame_engine_outputs as engine_out,
    frame_engine_wire as wire,
)
from src.domain.processing_choice import ProcessingChoice, resolve_choice
from src.domain.results import ClassOpinion
from src.services.curation import ingest_classify_items as classify_items, ingest_gpu_decode
from src.services.curation.ingest_recipe import IngestRecipe, curation_recipe
from src.services.curation.item_doc import Classification
from tests.domain.fold_support import PRIMARY, VIEW, Log, detection, folded, inputs, t


if TYPE_CHECKING:
    from _record_fake import Record

CLASSIFIER = ServedModels.CLASSIFY_MODEL
SPEC = wire.CropClassifySpec(CLASSIFIER, 224, 32, 'center_crop_antialias', 1)
#: The classifier's own labels: one is a class of the project, one is not.
LABELS = {0: 'Widget', 1: 'sports car'}

pytestmark = pytest.mark.usefixtures('offline_photos')


def _choice(*stages: str) -> ProcessingChoice:
    return resolve_choice('workspace', stages=set(stages), allowed=faces_switch(True))


def _recipe(*stages: str) -> IngestRecipe:
    return curation_recipe(None, _choice(*stages))


@pytest.fixture(autouse=True)
def _classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    async def spec(*_a: Any, **_k: Any) -> wire.CropClassifySpec:
        return SPEC

    monkeypatch.setattr(ingest_gpu_decode, 'classify_spec', spec)
    monkeypatch.setattr(classify_items, 'get_class_names', lambda _model: LABELS)


def _outputs(*rows: tuple[int, float] | None) -> dict[str, Any]:
    return {
        engine_out.CROP_CLASS_IDS: np.array([[r[0] if r else 0] for r in rows], np.int32).reshape(-1, 1),
        engine_out.CROP_CLASS_SCORES: np.array([[r[1] if r else 0.0] for r in rows], np.float32).reshape(-1, 1),
        engine_out.CROP_CLASSIFIED: np.array([r is not None for r in rows], np.bool_),
    }  # fmt: skip


# ------------------------------------------------------------------ the answer


def test_the_answer_is_read_by_the_models_own_names_and_a_box_not_sent_has_none() -> None:
    read = classify_items.classifications(_outputs((1, 0.75), None, (0, 0.5)), SPEC, 3)
    assert read == [Classification('sports car', 0.75), None, Classification('Widget', 0.5)]


def test_a_class_number_the_model_has_no_name_for_is_refused_never_named_by_number() -> None:
    with pytest.raises(ValueError, match='no name for class 7'):
        classify_items.classifications(_outputs((7, 0.9)), SPEC, 1)


def test_an_answer_with_the_wrong_number_of_rows_is_refused() -> None:
    with pytest.raises(ValueError, match='2 boxes'):
        classify_items.classifications(_outputs((0, 0.9)), SPEC, 2)


# ------------------------------------------------------------------ the writer rule (D1)

NAMES = {'bus': (3, 'bus')}


def _opinion(name: str) -> ClassOpinion:
    row = classify_items.classifier_opinion(Classification(name, 0.9), 10, NAMES)
    return ClassOpinion(
        source=row['source'],
        analyser_name=CLASSIFIER,
        outcome=row['outcome'],
        created_at=t(1),
        class_name=row['class_name'],
        confidence=row['confidence'],
        raw_class=row['raw_class'],
        analyser_id=row['analyser_id'],
    )


def test_a_name_that_is_a_project_class_is_the_objects_class_from_the_classifier() -> None:
    state = folded(
        inputs(opinions=[_opinion('Bus')], detections=[detection(class_name='car')])
    ).state
    assert (state.class_name, state.class_source) == ('bus', f'{CLASSIFIER}_model')


def test_a_name_that_is_no_project_class_is_kept_and_the_detectors_class_stays() -> None:
    row = classify_items.classifier_opinion(Classification('sports car', 0.9), 10, NAMES)
    assert (row['class_name'], row['class_id_hint'], row['raw_class']) == (None, None, 'sports car')
    plain = folded(inputs(detections=[detection(class_name='car')])).state
    suggested = folded(
        inputs(opinions=[_opinion('sports car')], detections=[detection(class_name='car')])
    ).state
    assert (suggested.class_name, suggested.class_source) == (plain.class_name, plain.class_source)


def test_an_answer_under_the_confident_bound_is_only_a_suggestion() -> None:
    """Under the bound the rest of the product reads an item again (0.80), so it is no class yet."""
    row = classify_items.classifier_opinion(Classification('bus', 0.79), 10, NAMES)
    assert (row['class_name'], row['class_id_hint'], row['outcome']) == (None, None, 'low_conf')
    assert (row['raw_class'], row['confidence']) == ('bus', 0.79)
    unsure = ClassOpinion(
        source='classifier',
        analyser_name=CLASSIFIER,
        outcome=row['outcome'],
        created_at=t(1),
        raw_class=row['raw_class'],
        confidence=row['confidence'],
        analyser_id=row['analyser_id'],
    )
    plain = folded(inputs(detections=[detection(class_name='car')])).state
    state = folded(inputs(opinions=[unsure], detections=[detection(class_name='car')])).state
    assert (state.class_name, state.class_source) == (plain.class_name, plain.class_source)


def test_an_answer_at_the_bound_is_the_class() -> None:
    row = classify_items.classifier_opinion(Classification('bus', 0.8), 10, NAMES)
    assert (row['class_name'], row['outcome']) == ('bus', 'model')


def test_the_bound_is_the_one_the_vlm_stages_read_again_under() -> None:
    import inspect

    from scripts.curation.vlm_cli import DEFAULT_CLASSIFIER_CONF_SKIP
    from scripts.curation.worker.combined_resolve import CLASSIFIER_HIGH_CONF_THRESHOLD
    from src.domain.ingest_class_sources import CLASSIFIER_CONFIDENT_MIN
    from src.routers.curation import pipeline_public, pipeline_start
    from src.services.curation.auto_label_run import run_auto_label

    assert CLASSIFIER_CONFIDENT_MIN == 0.80
    assert DEFAULT_CLASSIFIER_CONF_SKIP == CLASSIFIER_CONFIDENT_MIN
    assert CLASSIFIER_HIGH_CONF_THRESHOLD == CLASSIFIER_CONFIDENT_MIN
    for entry in (
        run_auto_label,
        pipeline_start.pipeline_auto_label_plan,
        pipeline_start.pipeline_auto_label_start,
        pipeline_public.pipeline_auto_label,
    ):
        default = inspect.signature(entry).parameters['classifier_confidence_skip_vlm'].default
        assert default == CLASSIFIER_CONFIDENT_MIN, entry.__name__


def test_after_a_class_rename_the_classifiers_old_name_is_only_a_suggestion() -> None:
    """The row still names the class as it was called; the project has no class of that name now."""
    stored = replace(_opinion('bus'), class_name='coach', class_id_hint=3, raw_class='coach')
    plain = folded(inputs(detections=[detection(class_name='car')])).state
    state = folded(inputs(opinions=[stored], detections=[detection(class_name='car')])).state
    assert (state.class_name, state.class_id, state.class_source) == (
        plain.class_name,
        plain.class_id,
        plain.class_source,
    )


def test_an_unresolved_name_of_another_source_still_decides_as_before() -> None:
    vlm = ClassOpinion(
        source='vlm',
        analyser_name='vlm',
        outcome='matched',
        created_at=t(1),
        class_name='coach',
        analyser_id=2,
    )
    state = folded(inputs(opinions=[vlm], detections=[detection(class_name='car')])).state
    assert (state.class_name, state.class_source) == (None, 'vlm')


def test_the_classifier_never_changes_a_class_a_person_set() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='op-1'))
    state = folded(inputs(log.claims, opinions=[_opinion('bus')])).state
    assert (state.class_name, state.class_source) == ('truck', 'human')
    assert PRIMARY  # the detector under it is the primary's


@pytest.mark.asyncio
async def test_the_classifiers_own_earlier_answer_is_replaced_by_one_with_no_project_class(
    record_rows: Record,
) -> None:
    """A re-run that now says a name the project has no class for must not leave the old class on the box."""
    from src.services.curation.ingest_classify_write import replace_opinions

    record_rows.items['c'] = (11, 7)
    record_rows.opinions['c'] = [
        classify_items.classifier_opinion(Classification('bus', 0.9), 10, NAMES)
    ]
    new = classify_items.classifier_opinion(Classification('sports car', 0.9), 10, NAMES)
    nothing: Any = None

    await replace_opinions(nothing, nothing, stale={11}, answers={11: new}, context=nothing)

    [row] = record_rows.opinions['c']
    assert (row['class_name'], row['raw_class']) == (None, 'sports car')


def test_an_opinion_without_a_class_never_replaces_one_that_has_a_class_for_any_source() -> None:
    """The classifier's writer deletes its own rows first (``ingest_classify_write``), so the guard of the upsert
    keeps no exemption for it: a combine merge cannot blank a target's row either."""
    from sqlalchemy.dialects import postgresql

    from src.db.models.items import ClassOpinion as Row
    from src.db.repos.results import _GUARDS

    guard = _GUARDS['class_opinions'](Row.__table__, postgresql.insert(Row).excluded)
    sql = str(guard.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}))
    assert 'excluded.source' not in sql


# ------------------------------------------------------------------ the plan


def test_the_plan_runs_the_classifier_with_its_spec_when_the_choice_does() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'classify')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, classify=SPEC)
    assert plan.branches == ('detect', 'classify_crops')
    assert plan.crop_classify == SPEC
    assert plan.crops == 'inline'
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_a_classify_stage_with_no_spec_is_refused_not_run_without_one() -> None:
    svc, *_ = engine_service(None)
    svc.recipe = _recipe('detect', 'classify')
    with pytest.raises(ValueError, match='classify'):
        ingest_gpu_decode.ingest_engine_plan(svc)


def test_the_classifier_is_one_of_the_models_a_plan_loads() -> None:
    from src.services.engine_inference import plan_models

    plan = wire.EnginePlan(branches=('classify_crops',), crop_classify=SPEC)
    assert plan_models(plan) == (CLASSIFIER,)


@pytest.mark.asyncio
async def test_the_classifiers_batch_is_cut_to_what_its_model_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services import engine_inference

    async def limit(_model: str) -> int:
        return 8

    monkeypatch.setattr(engine_inference, 'model_max_batch', limit)
    plan = wire.EnginePlan(branches=('classify_crops',), crop_classify=SPEC)
    fitted = await engine_inference.fit_batches(plan)
    assert fitted.crop_classify == replace(SPEC, batch=8)


# ------------------------------------------------------------------ the ingest


def _service(tmp_path: Any, *stages: str) -> tuple[Any, ...]:
    registry = FakeClassRegistry([_FakeClassEntry(1, 'widget')])
    svc, _frame_engine, engine, sizes = engine_service(tmp_path, registry=registry)
    svc.recipe = _recipe(*stages)
    return svc, engine, sizes


@pytest.mark.parametrize(
    ('class_id', 'class_name', 'raw'), [(0, 'widget', 'Widget'), (1, None, 'sports car')]
)
@pytest.mark.asyncio
async def test_an_ingested_object_has_the_classifiers_answer_as_an_opinion(
    tmp_path: Any, record_rows: Record, class_id: int, class_name: str | None, raw: str
) -> None:
    svc, engine, sizes = _service(tmp_path, 'detect', 'classify')
    engine.classified = [(class_id, 0.8)]
    photo = register(sizes, _jpeg_bytes((640, 480), seed=51), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/c.jpg'])

    assert result.summary.successful == 1
    [call] = engine.calls
    assert call['plan'].crop_classify == SPEC
    [rows] = record_rows.opinions.values()
    [row] = [r for r in rows if r['source'] == 'classifier']
    assert (row['class_name'], row['raw_class'], row['outcome']) == (class_name, raw, 'model')
    assert row['confidence'] == pytest.approx(0.8)
    assert row['analyser_id'] == record_rows.analysers[('classifier', CLASSIFIER, '')]
    ledger = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'classifier']
    assert ledger == [('done', None)]


@pytest.mark.asyncio
async def test_a_photo_stored_with_classify_off_says_stage_off_and_stores_no_opinion_of_it(
    tmp_path: Any, record_rows: Record
) -> None:
    svc, engine, sizes = _service(tmp_path, 'detect')
    photo = register(sizes, _jpeg_bytes((640, 480), seed=52), (640, 480))
    await svc.ingest_batch(offline_files([photo]), ['/x/d.jpg'])
    assert not engine.calls[0]['plan'].runs('classify_crops')
    assert not any(
        r['source'] == 'classifier' for rows in record_rows.opinions.values() for r in rows
    )
    ledger = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'classifier']
    assert ledger == [('skipped', 'stage_off')]


@pytest.mark.asyncio
async def test_a_photo_an_import_stores_while_classify_is_on_waits_for_a_classify_run(
    record_rows: Record,
) -> None:
    from _content_fake import offline_file

    from curation.ingest_fakes import _make_service, adopted_context
    from src.services.curation.item_doc import DetectedItem

    svc, _ = _make_service(detections=[])
    svc.recipe = _recipe('detect', 'classify', 'embed_crops')
    item = DetectedItem((40.0, 40.0, 90.0, 90.0), 0.9, class_name='widget')
    item.box_detector, item.box_detector_version = 'primary_end2end', '1'
    ctx = await adopted_context(
        svc, offline_file(_jpeg_bytes(seed=53)), '/x/i.jpg', 'import', [item]
    )
    outcome = await svc.index_items(ctx, [item])
    assert outcome.result.status == 'success'
    rows = [(e.state, e.reason) for e in record_rows.ledger if e.kind == 'classifier']
    assert rows == [('pending', None)]


def test_two_boxes_that_join_one_item_keep_one_opinion_of_a_source() -> None:
    """One upsert statement may not name a row twice; the surer answer stands."""
    from src.services.record.attach import FoundObject, _result_writes

    def found(crop_id: str, confidence: float) -> FoundObject:
        row = classify_items.classifier_opinion(Classification('bus', confidence), 10, NAMES)
        return FoundObject(
            crop_id, (0.0, 0.0, 1.0, 1.0), {'analyser_id': 1}, {'class_opinions': [row]}
        )

    writes = _result_writes({7: [found('a', 0.4), found('b', 0.6)]}, {'a': 1, 'b': 1})
    [opinions] = [w for w in writes if w.table == 'class_opinions']
    assert [(r['item_key'], r['confidence']) for r in opinions.rows] == [(1, 0.6)]


# ------------------------------------------------------------------ the vocabularies


def test_the_classifiers_source_is_a_classifier_source() -> None:
    from src.domain.ingest_class_sources import classifier_class_sources, confident_class_sources

    assert f'{CLASSIFIER}_model' in classifier_class_sources()
    assert f'{CLASSIFIER}_model' in confident_class_sources()


@pytest.mark.asyncio
async def test_a_classify_model_that_is_not_installed_refuses_the_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.curation import stage_model

    monkeypatch.setattr(stage_model, '_installed', lambda _stage: False)
    with pytest.raises(RequestRejectedError) as err:
        await stage_model.require_stage_model('classify')
    detail = err.value.detail
    assert (err.value.status_code, detail['reason'], detail['stage']) == (
        409,
        'model_missing',
        'classify',
    )
