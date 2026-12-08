"""The loop never writes a class a person or an import owns, a validated class, a holdout
item or an excluded item; one case per item class. A machine label the propagated opinion
outranks (a classifier's, a detector proposal) is written. A machine opinion ranked above it (the
item's own VLM answer, an import suggestion, an open-vocabulary target, 15a section 4.2) or a
clear that hid the loop's analyser keeps the class: that member is not written but counted as
outranked, so the loop never counts a write nobody sees. The rule is the propagation builder's,
run on the item as the fold shows it (a person's claim outranks the loop's opinion row besides)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from curation.seen_fakes import BOX, REGISTRY, SETTINGS, T0, seen, seen_of
from src.domain import claim_builders
from src.domain.claim_payloads import HiddenOpinion
from src.domain.claims import commit
from src.domain.results import ClassOpinion, DetectionResult, ItemInputs, ItemRow
from src.services.curation.assist_loop.propagate import Refused, _propagation_builder
from src.services.curation.class_label import ItemLabel


OP = '01a1b00f-8d37-77d2-a545-50e87fe15f52'
LABEL = ItemLabel.propagated(class_id=4, class_name='car', run_id='alp1', writer='assist_loop:alp1')

NEVER_WRITTEN: dict[str, dict[str, Any]] = {
    'human': {'class_source': 'human', 'class_validated': True},
    'human_move': {'class_source': 'human_move', 'class_validated': True},
    'vlm_human_confirmed': {'class_source': 'vlm_human_confirmed', 'class_validated': True},
    'validated_import': {'class_source': 'external_label', 'class_validated': True},
    'holdout': {'class_source': 'vlm', 'holdout': True},
    'excluded': {'class_source': 'vlm', 'excluded': True},
}
WRITTEN: dict[str, dict[str, Any]] = {
    'classifier_labeled': {'class_source': 'primary_model', 'class_validated': False},
    'detector_proposal': {'class_source': 'primary_proposal', 'class_validated': False},
}
ANALYSER = 9


def _builder(refused: Refused) -> Any:
    return _propagation_builder(LABEL, OP, ANALYSER, refused, registry=REGISTRY, settings=SETTINGS)


def _build(fields: dict[str, Any]) -> tuple[Any, set[str]]:
    refused = Refused()
    item = seen(class_id=7, class_name='truck', **fields)
    act = _builder(refused)(item)
    assert refused.outranked == set()
    return act, refused.locked


def _opinion(source: Any, **fields: Any) -> ClassOpinion:
    return ClassOpinion(
        source=source,
        analyser_name=source,
        outcome='matched',
        created_at=T0,
        class_name='person',
        class_id_hint=7,
        **fields,
    )


def _inputs(*opinions: ClassOpinion) -> ItemInputs:
    return ItemInputs(
        item=ItemRow(crop_id=f'{1:032x}', photo_key=7, created_at=T0),
        frame=1,
        detections=(
            DetectionResult(
                'detector', 'primary', '1', BOX, T0, class_name='car', confidence=0.9, analyser_id=1
            ),
        ),
        opinions=opinions,
    )


OUTRANKING: dict[str, ClassOpinion] = {
    'own_vlm_answer': _opinion('vlm', analyser_id=21),
    'vlm_unmatched_answer': ClassOpinion(
        source='vlm', analyser_name='vlm', outcome='unmatched', created_at=T0, analyser_id=21
    ),
    'import_suggestion': _opinion('import_suggestion', analyser_id=22, import_id='imp-1'),
    'open_vocab_target': _opinion('open_vocab_target', analyser_id=23),
}


@pytest.mark.parametrize('name', sorted(NEVER_WRITTEN))
def test_no_locked_validated_holdout_or_excluded_item_is_ever_written(name: str) -> None:
    act, locked = _build(NEVER_WRITTEN[name])
    assert act.empty, f'{name} was written'
    assert len(locked) == 1


@pytest.mark.parametrize('name', sorted(WRITTEN))
def test_a_machine_label_the_propagated_opinion_outranks_is_written(name: str) -> None:
    act, locked = _build(WRITTEN[name])
    [write] = act.results
    assert write.rows[0]['class_name'] == 'car'
    assert write.rows[0]['op_id'] == uuid.UUID(OP)
    assert locked == set()


def test_a_propagation_never_writes_a_box() -> None:
    act, _ = _build(WRITTEN['classifier_labeled'])
    assert list(act.claims) == []
    assert {w.table for w in act.results} == {'class_opinions'}


def test_a_classifier_opinion_is_overwritten_by_the_propagation() -> None:
    refused = Refused()
    act = _builder(refused)(seen_of(_inputs(_opinion('classifier', analyser_id=24))))
    assert not act.empty
    assert refused == Refused()


@pytest.mark.parametrize('name', sorted(OUTRANKING))
def test_a_member_whose_own_higher_ranked_opinion_keeps_the_class_is_counted_not_written(
    name: str,
) -> None:
    refused = Refused()
    item = seen_of(_inputs(OUTRANKING[name]))
    act = _builder(refused)(item)
    assert act.empty, f'{name}: the propagated opinion would never show'
    assert refused.outranked == {item.view.crop_id}
    assert refused.locked == set()


def test_a_clear_that_hid_the_loops_analyser_keeps_hiding_a_new_propagation() -> None:
    """A person cleared an earlier loop's label: the clear lists the analyser's pair, so a later
    loop's opinion from the same analyser stays hidden and is not counted as written."""
    base = _inputs(_opinion('assist_propagated', analyser_id=ANALYSER, op_id=OP))
    view = seen_of(base).view
    drafts = claim_builders.clear_class(
        view,
        hidden=[HiddenOpinion(source='assist_propagated', analyser_id=ANALYSER)],
        op_id='01a1b00f-8d37-77d2-a545-50e87fe15f53',
    )
    cleared = ItemInputs(
        item=base.item,
        frame=base.frame,
        detections=base.detections,
        opinions=base.opinions,
        claims=tuple(commit(d, claim_id=i + 1, at=T0) for i, d in enumerate(drafts)),
    )
    refused = Refused()
    item = seen_of(cleared)
    act = _builder(refused)(item)
    assert act.empty
    assert refused.outranked == {item.view.crop_id}
