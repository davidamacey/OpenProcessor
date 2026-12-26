"""A held-out item keeps its class in the target of a combine (no database): a source answer given
after the source's freeze stays one the freeze leaves out."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain import claim_builders as cb
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ItemDrawn
from src.domain.fold_class import freeze_machine_class
from src.services.projects.combine.dedup import MergeDecision
from src.services.projects.combine.item_copy import hint_borrower, renamer
from src.services.projects.combine.merge_copy import merge_writes
from tests.domain.fold_support import BOX, IDS, REGISTRY, SETTINGS, VIEW, Log, folded, inputs, t

from .source_fakes import item, mapping
from .writer_carry import carry, fold_in_target, row, source_opinion


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft
    from src.services.record.human import Seen

PER_SOURCE = mapping('src', car='car', truck='truck').per_source['src']


def _move() -> list[ClaimDraft]:
    return cb.move_to_cluster(VIEW, partition_id='p', cluster_uid='u', op_id='m')


def _frozen_source(before: list[dict[str, Any]]) -> Log:
    """A source item frozen with the class its rows gave it then."""
    log = Log()
    machine = freeze_machine_class(
        inputs(opinions=[source_opinion(r) for r in before]), REGISTRY, SETTINGS
    )
    log.add(cb.holdout_freeze(VIEW, freeze_id='f1', machine_class=machine, op_id='f'))
    return log


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('before', 'after', 'kept'),
    [
        (
            [row('vlm', 'car', at=1)],
            row('open_vocab_target', 'truck', at=500),
            'car',
        ),
        ([], {**row('adopted_detector', 'truck', at=500), 'op_id': 'o'}, None),
    ],
    ids=['a_class_before_the_freeze', 'no_class_before_the_freeze'],
)
@pytest.mark.parametrize('detected', [True, False], ids=['detected', 'drawn'])
async def test_a_copied_held_out_item_keeps_its_class_when_it_is_moved_in_the_target(
    monkeypatch: pytest.MonkeyPatch,
    before: list[dict[str, Any]],
    after: dict[str, Any],
    kept: str | None,
    detected: bool,
) -> None:
    log = _frozen_source(before)
    if not detected:
        log.add([cb.human_draft(ClaimKind.ITEM_DRAWN, VIEW, ItemDrawn(bbox=BOX), op_id='d')])
    rows = [*before, after]
    log_moved = Log(claims=list(log.claims), clock=log.clock)
    log_moved.add(_move())
    seen = () if not detected else None
    source = folded(
        inputs(log_moved.claims, detections=seen, opinions=[source_opinion(r) for r in rows])
    ).state
    assert source.class_name == kept  # the source itself leaves the later answer out

    carried = await carry(monkeypatch, log.claims, rows, detected=detected)
    target = fold_in_target(carried, _move(), detections=seen).state

    assert target.holdout
    assert target.class_name == kept


@pytest.mark.asyncio
async def test_the_first_of_two_freezes_is_the_one_later_answers_are_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fold reads an item's first live freeze, so an answer given between two freezes is after it."""
    first = _frozen_source([row('vlm', 'car', at=1)])
    log = Log(claims=list(first.claims), clock=900)
    log.add(cb.holdout_freeze(VIEW, freeze_id='f2', machine_class=None, op_id='f2'))
    rows = [row('vlm', 'car', at=1), row('open_vocab_target', 'truck', at=500)]

    carried = await carry(monkeypatch, log.claims, rows)

    assert fold_in_target(carried, _move()).state.class_name == 'car'


@pytest.mark.asyncio
async def test_without_a_carried_freeze_a_copied_row_keeps_its_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = _frozen_source([row('vlm', 'car', at=1)])
    rows = [row('vlm', 'car', at=1), row('open_vocab_target', 'truck', at=500)]

    carried = await carry(monkeypatch, log.claims, rows, holdout='recompute')

    assert [r['created_at'] for r in carried.rows] == [t(1), t(500)]


def test_a_merge_that_carries_a_freeze_dates_the_answers_given_after_it() -> None:
    """The merge takes the incoming label onto an item not held out so far and freezes it: the incoming
    answer from after its source's freeze must stay after the target's."""
    log = _frozen_source([row('vlm', 'car', at=1)])
    rows = [row('vlm', 'car', at=1), row('open_vocab_target', 'truck', at=500)]
    incoming = item(1, cls='car', results={'class_opinions': rows}, class_claim_id=None)
    incoming = incoming.__class__(
        incoming.keys, incoming.state, 'car', tuple(log.claims), incoming.results
    )
    held = SimpleNamespace(key=5, view=VIEW, state=SimpleNamespace(holdout=False))

    out = merge_writes(
        incoming,
        MergeDecision(0, 'merge', 0, take_incoming_label=True),
        cast('Seen', held),
        job_id=uuid.uuid4(),
        source_slug='src',
        held_origin='a:c1',
        op_id=uuid.uuid4(),
        rename=renamer(PER_SOURCE, IDS, REGISTRY),
        borrow_hint=hint_borrower(incoming, REGISTRY),
        freeze=True,
    )

    written = [r for w in out.results if w.table == 'class_opinions' for r in w.rows]
    target = Log(clock=1000)
    target.add(out.claims)
    target.add(_move())
    state = folded(inputs(target.claims, opinions=[source_opinion(r) for r in written])).state
    assert state.holdout
    assert state.class_name == 'car'
