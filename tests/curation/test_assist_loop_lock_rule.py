"""The loop never writes a class a person or an import owns, a validated class, a holdout
item or an excluded item; one case per item class. An unvalidated import and a VLM-labeled
item are machine labels and are written. The rule is the propagation builder's, run on the item
as the fold shows it (a person's claim outranks the loop's opinion row besides)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from curation.seen_fakes import seen
from src.services.curation.assist_loop.propagate import _propagation_builder
from src.services.curation.class_label import ItemLabel


OP = '01a1b00f-8d37-77d2-a545-50e87fe15f52'
LABEL = ItemLabel.propagated(class_id=4, class_name='car', run_id='alp1', writer='assist_loop:alp1')

NEVER_WRITTEN: dict[str, dict[str, Any]] = {
    'human': {'class_source': 'human', 'class_validated': True},
    'human_move': {'class_source': 'human_move', 'class_validated': True},
    'vlm_human_confirmed': {'class_source': 'vlm_human_confirmed', 'class_validated': True},
    'validated_import': {'class_source': 'external_label', 'class_validated': True},
    'auto_promoted': {
        'class_source': 'cluster_majority_agreement',
        'class_validated': True,
    },
    'holdout': {'class_source': 'vlm', 'holdout': True},
    'excluded': {'class_source': 'vlm', 'excluded': True},
}
WRITTEN: dict[str, dict[str, Any]] = {
    'suggested_import': {
        'class_source': 'external_label',
        'label_source': 'import',
        'class_validated': False,
    },
    'vlm_labeled': {'class_source': 'vlm', 'label_source': 'vlm', 'class_validated': False},
}


def _build(fields: dict[str, Any]) -> tuple[Any, set[str]]:
    locked: set[str] = set()
    item = seen(class_id=7, class_name='truck', **fields)
    return _propagation_builder(LABEL, OP, 9, locked)(item), locked


@pytest.mark.parametrize('name', sorted(NEVER_WRITTEN))
def test_no_locked_validated_holdout_or_excluded_item_is_ever_written(name: str) -> None:
    act, locked = _build(NEVER_WRITTEN[name])
    assert act.empty, f'{name} was written'
    assert len(locked) == 1


@pytest.mark.parametrize('name', sorted(WRITTEN))
def test_an_unvalidated_import_and_a_vlm_label_are_machine_labels_and_are_written(
    name: str,
) -> None:
    act, locked = _build(WRITTEN[name])
    [write] = act.results
    assert write.rows[0]['class_name'] == 'car'
    assert write.rows[0]['op_id'] == uuid.UUID(OP)
    assert locked == set()


def test_a_propagation_never_writes_a_box() -> None:
    act, _ = _build(WRITTEN['vlm_labeled'])
    assert list(act.claims) == []
    assert {w.table for w in act.results} == {'class_opinions'}
