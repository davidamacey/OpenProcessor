"""A class renamed in a source between an answer and the combine: the source's holdout and clears still hold in
the target (no database)."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain import claim_builders as cb
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import HoldoutFrozen, ItemDrawn, MachineClass
from src.domain.fold_class import freeze_machine_class, present_opinions
from src.domain.results import RegistryClass, RegistrySnapshot
from src.services.projects.combine.dedup import MergeDecision
from src.services.projects.combine.item_copy import hint_borrower, renamer
from src.services.projects.combine.merge_copy import merge_writes
from tests.domain.fold_support import BOX, IDS, REGISTRY, SETTINGS, VIEW, Log, folded, inputs

from .source_fakes import item, mapping
from .writer_carry import Carried, carry, fold_in_target, row, source_opinion


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim, ClaimDraft
    from src.services.record.human import Seen


OTHERS = (RegistryClass(2, 'truck'), RegistryClass(3, 'bus'))
RENAMED = RegistrySnapshot((RegistryClass(1, 'automobile', former_keys=('car',)), *OTHERS))
"""The source after ``car`` (id 1) was renamed to ``automobile``."""
REUSED = RegistrySnapshot((*RENAMED.classes, RegistryClass(9, 'car')))
"""The same, with the old name given to a new class since."""
NAMES = {'automobile': 'van', 'truck': 'truck', 'bus': 'bus'}
"""The mapping speaks of the source's present names; ``van`` (id 4) is what the renamed class becomes."""


def _seen(log: Log, rows: Sequence[dict[str, Any]]) -> Any:
    return inputs(log.claims, opinions=[source_opinion(r) for r in rows])


def _freeze(log: Log, rows: Sequence[dict[str, Any]]) -> None:
    """A freeze made before the rename: it records the class of that time."""
    machine = freeze_machine_class(_seen(log, rows), REGISTRY, SETTINGS)
    log.add(cb.holdout_freeze(VIEW, freeze_id='f1', machine_class=machine, op_id='f'))


def _clear(log: Log, rows: Sequence[dict[str, Any]]) -> None:
    log.add(cb.clear_class(VIEW, hidden=present_opinions(_seen(log, rows)), op_id='c'))


def _move() -> list[ClaimDraft]:
    return cb.move_to_cluster(VIEW, partition_id='p', cluster_uid='u', op_id='m')


def _merge(claims: Sequence[Claim], rows: list[dict[str, Any]]) -> Carried:
    """The merge of the source item onto an item the target holds that is not held out so far."""
    source = item(1, cls='car', results={'class_opinions': rows}, class_claim_id=None)
    incoming = source.__class__(source.keys, source.state, 'car', tuple(claims), source.results)
    held = SimpleNamespace(key=5, view=VIEW, state=SimpleNamespace(holdout=False))
    out = merge_writes(
        incoming,
        MergeDecision(0, 'merge', 0, take_incoming_label=True),
        cast('Seen', held),
        job_id=uuid.uuid4(),
        source_slug='src',
        held_origin='a:c1',
        op_id=uuid.uuid4(),
        rename=renamer(mapping('src', **NAMES).per_source['src'], IDS, RENAMED),
        borrow_hint=hint_borrower(incoming, RENAMED),
        freeze=True,
    )
    return Carried(
        out.claims, [r for w in out.results if w.table == 'class_opinions' for r in w.rows]
    )


async def _combined(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    log: Log,
    rows: list[dict[str, Any]],
    registry: RegistrySnapshot = RENAMED,
) -> Carried:
    """The source item through one of the three ways a combine writes it."""
    if path == 'merge':
        return _merge(log.claims, rows)
    claims = list(log.claims)
    if path == 'drawn':
        drawn = Log(claims=list(claims), clock=log.clock)
        drawn.add([cb.human_draft(ClaimKind.ITEM_DRAWN, VIEW, ItemDrawn(bbox=BOX), op_id='d')])
        claims = drawn.claims
    return await carry(
        monkeypatch,
        claims,
        rows,
        detected=path == 'detected',
        registry=registry,
        names=NAMES,
    )


def _frozen_class(carried: Carried) -> tuple[str, int | None] | None:
    (freeze,) = [d for d in carried.claims if d.kind is ClaimKind.HOLDOUT_FROZEN]
    assert isinstance(freeze.payload, HoldoutFrozen)
    machine = freeze.payload.machine_class
    return None if machine is None else (machine.class_name, machine.class_id_hint)


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['detected', 'drawn', 'merge'])
async def test_a_freeze_made_before_the_rename_is_carried_as_the_target_class(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    rows = [row('vlm', 'car', at=1)]
    log = Log()
    _freeze(log, rows)
    source = folded(_seen(log, rows), registry=RENAMED).state
    assert (source.class_id, source.class_name) == (1, 'automobile')

    carried = await _combined(monkeypatch, path, log, rows)

    assert _frozen_class(carried) == ('van', 4)
    target = fold_in_target(carried, _move()).state
    assert (target.holdout, target.class_id, target.class_name) == (True, 4, 'van')


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['detected', 'drawn'])
@pytest.mark.parametrize('order', ['cleared', 'cleared_then_held', 'held_then_cleared'])
async def test_a_clear_still_hides_the_answer_of_the_renamed_class(
    monkeypatch: pytest.MonkeyPatch, order: str, path: str
) -> None:
    rows = [row('vlm', 'car', at=1)]
    log = Log()
    steps = {
        'cleared': (_clear,),
        'cleared_then_held': (_clear, _freeze),
        'held_then_cleared': (_freeze, _clear),
    }[order]
    for step in steps:
        step(log, rows)
    assert folded(_seen(log, rows), registry=RENAMED).state.class_name is None

    carried = await _combined(monkeypatch, path, log, rows)

    assert fold_in_target(carried).state.class_name is None
    if order != 'cleared':
        assert _frozen_class(carried) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['detected', 'drawn', 'merge'])
async def test_only_the_cleared_answer_stays_hidden_after_the_rename(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    cleared = row('open_vocab_target', 'car', at=1)
    log = Log(clock=2)
    _clear(log, [cleared])
    rows = [cleared, row('vlm', 'bus', at=500)]
    assert folded(_seen(log, rows), registry=RENAMED).state.class_name == 'bus'

    carried = await _combined(monkeypatch, path, log, rows)

    hidden_left_out = ['vlm'] if path == 'merge' else ['open_vocab_target', 'vlm']
    assert sorted(r['source'] for r in carried.rows) == hidden_left_out
    assert fold_in_target(carried).state.class_name == 'bus'


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['detected', 'drawn', 'merge'])
async def test_an_answer_after_the_freeze_under_the_old_name_is_renamed_and_dated(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    rows = [row('vlm', 'truck', at=1), row('open_vocab_target', 'car', at=500)]
    log = Log()
    _freeze(log, rows[:1])

    carried = await _combined(monkeypatch, path, log, rows)

    (later,) = [r for r in carried.rows if r['source'] == 'open_vocab_target']
    assert (later['class_name'], later['class_id_hint']) == ('van', 4)
    assert not isinstance(later['created_at'], dt.datetime)  # dated as it is written
    assert fold_in_target(carried, _move()).state.class_name == 'truck'


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['detected', 'drawn'])
async def test_an_old_freeze_on_a_reused_name_borrows_its_id_beside_a_later_answer(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """The freeze recorded no class id and the old name has a new class: the id comes from the item's own
    answer of before the freeze, read with its source time, not the time the combine gives later rows."""
    rows = [row('vlm', 'car', at=1), row('open_vocab_target', 'truck', at=500)]
    log = Log()
    frozen = HoldoutFrozen(
        freeze_id='f1', machine_class=MachineClass(class_name='car', source='vlm')
    )
    log.add([cb.human_draft(ClaimKind.HOLDOUT_FROZEN, VIEW, frozen, op_id='f')])
    assert folded(_seen(log, rows), registry=REUSED).state.class_name == 'automobile'

    carried = await _combined(monkeypatch, path, log, rows, REUSED)

    assert _frozen_class(carried) == ('van', 4)
    assert fold_in_target(carried, _move()).state.class_name == 'van'
