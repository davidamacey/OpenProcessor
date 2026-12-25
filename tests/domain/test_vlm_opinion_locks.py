"""A stored VLM opinion never undoes a person's decision: the fold decides (15a 4.2).

The VLM writers store an opinion and nothing else, so the lock rule is the shape of the data. Each
case folds an item whose class was decided by a claim, then lays a later VLM opinion over it: the
class stays. The open-vocabulary target keeps its class too and serves the answer as the suggestion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.domain import (
    claim_builders as cb,
    claim_builders_combine as cbc,
    claim_builders_import as cbi,
)
from src.domain.fold_class import freeze_machine_class
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from tests.domain.fold_support import REGISTRY, SETTINGS, VIEW, Log, folded, inputs, opinion


if TYPE_CHECKING:
    from src.domain.results import ClassOpinion, OpinionOutcome

LATER = 500


def _vlm(name: str = 'bus') -> ClassOpinion:
    return opinion('vlm', name, at=LATER, confidence_cat='high')


def test_a_person_s_class_keeps_its_class_after_a_vlm_opinion() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='h'))
    state = folded(inputs(log.claims, opinions=[_vlm()])).state
    assert (state.class_name, state.class_source) == ('truck', 'human')


def test_an_import_validated_class_keeps_its_class_after_a_vlm_opinion() -> None:
    log = Log()
    log.add(cbi.import_label(VIEW, import_id='i1', class_name='truck', class_id_hint=2, op_id='i'))
    state = folded(inputs(log.claims, opinions=[_vlm()])).state
    assert (state.class_name, state.class_validated) == ('truck', True)
    assert state.class_source == LABEL_IMPORT_CLASS_SOURCE


def test_a_class_carried_by_a_combine_from_a_person_keeps_its_class_after_a_vlm_opinion() -> None:
    source = Log()
    source.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='s'))
    log = Log()
    log.add(
        cbc.carry_item_claims(
            source.claims,
            job_id='job1',
            source_slug='src',
            op_id='c',
            photo_key=VIEW.photo_key,
            rename=lambda name, _hint: (name, {'car': 1, 'truck': 2, 'bus': 3}.get(name)),
            borrow_hint=lambda _name, _at: None,
            class_claim_id=1,
            freeze=False,
        )
    )
    state = folded(inputs(log.claims, opinions=[_vlm()])).state
    assert (state.class_name, state.class_source) == ('truck', 'human')


def test_a_frozen_holdout_item_keeps_its_class_after_a_vlm_opinion() -> None:
    before = inputs(opinions=[opinion('classifier', 'car', outcome='model', at=1)])
    log = Log()
    log.add(
        cb.holdout_freeze(
            VIEW,
            freeze_id='f1',
            machine_class=freeze_machine_class(before, REGISTRY, SETTINGS),
            op_id='f',
        )
    )
    state = folded(
        inputs(log.claims, opinions=[opinion('classifier', 'car', outcome='model', at=1), _vlm()])
    ).state
    assert state.holdout
    assert state.class_name == 'car'


def test_an_open_vocabulary_target_keeps_its_class_and_serves_the_proposal_as_the_suggestion() -> (
    None
):
    target = opinion('open_vocab_target', 'car', at=1)
    proposal = opinion('vlm', None, at=LATER, outcome='new_class_pending', proposed_class='pylon')
    state = folded(inputs(opinions=[target, proposal])).state
    assert (state.class_name, state.class_source) == ('car', 'open_vocab_target')
    assert (state.vlm_suggestion_class_id, state.vlm_suggestion_name) == (None, 'pylon')


def test_an_open_vocabulary_target_the_answer_agrees_with_has_no_suggestion() -> None:
    target = opinion('open_vocab_target', 'car', at=1)
    state = folded(inputs(opinions=[target, _vlm('car')])).state
    assert (state.class_name, state.class_source) == ('car', 'open_vocab_target')
    assert (state.vlm_suggestion_class_id, state.vlm_suggestion_name) == (None, None)


def test_a_matched_answer_that_disagrees_with_an_open_vocabulary_target_is_the_name_only_suggestion() -> (
    None
):
    target = opinion('open_vocab_target', 'car', at=1)
    state = folded(inputs(opinions=[target, _vlm('bus')])).state
    assert (state.class_name, state.class_source) == ('car', 'open_vocab_target')
    assert (state.vlm_suggestion_class_id, state.vlm_suggestion_name) == (None, 'bus')


def test_an_empty_answer_gives_an_open_vocabulary_target_no_suggestion() -> None:
    target = opinion('open_vocab_target', 'car', at=1)
    empty = opinion('vlm', None, at=LATER, outcome='empty')
    state = folded(inputs(opinions=[target, empty])).state
    assert (state.vlm_suggestion_class_id, state.vlm_suggestion_name) == (None, None)


@pytest.mark.parametrize('outcome', ['unmatched', 'new_class_pending', 'empty'])
def test_no_vlm_outcome_clears_a_person_s_class(outcome: OpinionOutcome) -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='h'))
    extra: dict[str, object] = {'raw_class': 'zzz'} if outcome == 'unmatched' else {}
    if outcome == 'new_class_pending':
        extra['proposed_class'] = 'pylon'
    vlm = opinion('vlm', None, at=LATER, outcome=outcome, **extra)
    state = folded(inputs(log.claims, opinions=[vlm])).state
    assert (state.class_name, state.class_source) == ('truck', 'human')


def test_the_target_source_is_in_the_catalog() -> None:
    from src.services.curation.class_sources import class_source_catalog

    entry = next(e for e in class_source_catalog() if e['id'] == 'open_vocab_target')
    assert entry['role'] == 'open_vocab'
