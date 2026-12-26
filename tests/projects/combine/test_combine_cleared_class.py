"""A person's cleared class survives a combine (no database): the target item has the class the
source item shows."""

from __future__ import annotations

from typing import Any

import pytest

from src.domain import claim_builders as cb
from src.domain.claim_kinds import ClaimKind
from src.domain.fold_class import freeze_machine_class, present_opinions
from tests.domain.fold_support import REGISTRY, SETTINGS, VIEW, Log, folded, inputs

from .writer_carry import carry, fold_in_target, row, source_opinion


ROWS = [row('vlm', 'car', at=1)]


def _clear(log: Log) -> None:
    """A person clears the class they see: the routes record every machine result present."""
    seen = inputs(log.claims, opinions=[source_opinion(r) for r in ROWS])
    log.add(cb.clear_class(VIEW, hidden=present_opinions(seen), op_id=f'c{len(log.claims)}'))


def _freeze(log: Log) -> None:
    seen = inputs(log.claims, opinions=[source_opinion(r) for r in ROWS])
    machine = freeze_machine_class(seen, REGISTRY, SETTINGS)
    log.add(cb.holdout_freeze(VIEW, freeze_id='f1', machine_class=machine, op_id='f'))


def _label(log: Log, name: str) -> None:
    log.add(cb.label(VIEW, class_name=name, class_id_hint=2, op_id=f'l{len(log.claims)}'))


def _log(*steps: Any) -> Log:
    log = Log()
    for step in steps:
        step(log)
    return log


def _truck(log: Log) -> None:
    _label(log, 'truck')


@pytest.mark.asyncio
@pytest.mark.parametrize('holdout', ['preserve_union', 'recompute'])
@pytest.mark.parametrize(
    'steps',
    [(_clear,), (_truck, _clear), (_freeze, _clear), (_clear, _freeze)],
    ids=['machine_class', 'person_class', 'held_then_cleared', 'cleared_then_held'],
)
async def test_a_cleared_item_has_no_class_in_the_target(
    monkeypatch: pytest.MonkeyPatch, steps: tuple[Any, ...], holdout: str
) -> None:
    log = _log(*steps)
    source = folded(inputs(log.claims, opinions=[source_opinion(r) for r in ROWS])).state
    assert source.class_name is None

    carried = await carry(monkeypatch, log.claims, ROWS, holdout=holdout)

    assert fold_in_target(carried).state.class_name is None


@pytest.mark.asyncio
async def test_a_label_given_after_a_clear_is_carried_and_the_clear_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = _log(_clear, _truck)
    decided = log.claims[-1].claim_id

    carried = await carry(monkeypatch, log.claims, ROWS, class_claim_id=decided)

    assert [d.kind for d in carried.claims] == [ClaimKind.CLASS_SET]
    assert fold_in_target(carried).state.class_name == 'truck'


@pytest.mark.asyncio
async def test_a_clear_a_person_undid_is_not_carried(monkeypatch: pytest.MonkeyPatch) -> None:
    log = _log(_clear)
    log.add([cb.withdraw(log.claims[-1].claim_id, VIEW, op_id='u')])

    carried = await carry(monkeypatch, log.claims, ROWS)

    assert fold_in_target(carried).state.class_name == 'car'
