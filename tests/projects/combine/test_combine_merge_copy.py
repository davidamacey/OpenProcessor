"""The rows a merge writes onto an item the target already holds (no database)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from src.domain import claim_builders as cb
from src.domain.fold_class import present_opinions
from src.services.projects.combine.dedup import MergeDecision
from src.services.projects.combine.item_copy import hint_borrower, renamer
from src.services.projects.combine.merge_copy import merge_writes
from tests.domain.fold_support import IDS, REGISTRY, VIEW, Log, folded, inputs, opinion

from .source_fakes import item, mapping
from .writer_carry import row, source_opinion


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim
    from src.services.record.human import Seen


ROW = row('vlm', 'car', at=1)
PER_SOURCE = mapping('b', car='car', truck='truck').per_source['b']


def _opinions_written(
    *, holdout: bool, rows: Sequence[dict[str, Any]] = (ROW,), claims: Sequence[Claim] = ()
) -> list[dict[str, Any]]:
    held = SimpleNamespace(key=5, view=VIEW, state=SimpleNamespace(holdout=holdout))
    source = item(1, cls='car', results={'class_opinions': list(rows)}, class_claim_id=None)
    incoming = source.__class__(source.keys, source.state, None, tuple(claims), source.results)
    out = merge_writes(
        incoming,
        MergeDecision(0, 'merge', 0, take_incoming_label=True),
        cast('Seen', held),
        job_id=uuid.uuid4(),
        source_slug='b',
        held_origin='a:c1',
        op_id=uuid.uuid4(),
        rename=renamer(PER_SOURCE, IDS, REGISTRY),
        borrow_hint=hint_borrower(incoming, REGISTRY),
        freeze=False,
    )
    assert out.claims  # the merge is recorded either way
    return [dict(r) for write in out.results if write.table == 'class_opinions' for r in write.rows]


def test_a_merge_takes_the_incoming_machine_label_onto_an_item_that_is_not_held_out() -> None:
    assert [r['item_key'] for r in _opinions_written(holdout=False)] == [5]


def test_a_merge_cannot_change_the_class_of_a_held_out_item_a_person_moved() -> None:
    """A copied opinion keeps the time of its source, so it reads as made before the freeze, and the fold of a
    held item a person moved after the freeze takes machine results up to the freeze."""
    log = Log()
    log.add(cb.holdout_freeze(VIEW, freeze_id='f1', machine_class=None, op_id='op1'))
    log.add(cb.move_to_cluster(VIEW, partition_id='p', cluster_uid='u', op_id='op2'))
    written = _opinions_written(holdout=True)
    brought = [opinion('vlm', r['class_name'], at=1) for r in written]  # before the freeze

    assert folded(inputs(log.claims, opinions=brought)).state.class_name is None
    assert written == []


def test_a_merge_leaves_behind_the_answer_a_person_cleared_in_the_source() -> None:
    """In the source the open-vocabulary detector said truck, a person cleared it, then the VLM said car,
    so the source shows car. The item that takes that label must not get truck back."""
    rows = [row('open_vocab_target', 'truck', at=1), row('vlm', 'car', at=3)]
    log = Log(clock=2)
    seen = inputs(log.claims, opinions=[source_opinion(rows[0])])
    log.add(cb.clear_class(VIEW, hidden=present_opinions(seen), op_id='c'))

    written = _opinions_written(holdout=False, rows=rows, claims=log.claims)

    brought = [source_opinion(r) for r in written]
    assert folded(inputs((), opinions=brought)).state.class_name == 'car'
    assert [r['source'] for r in written] == ['vlm']
