"""The rows a merge writes onto an item the target already holds (no database)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from src.domain import claim_builders as cb
from src.services.projects.combine.dedup import MergeDecision
from src.services.projects.combine.merge_copy import merge_writes
from tests.domain.fold_support import VIEW, Log, folded, inputs, opinion

from .source_fakes import item


if TYPE_CHECKING:
    from src.services.record.human import Seen


ROW = {'source': 'vlm', 'class_name': 'car', 'class_id_hint': 1, 'outcome': 'matched'}


def _opinions_written(*, holdout: bool) -> list[dict[str, Any]]:
    held = SimpleNamespace(key=5, view=VIEW, state=SimpleNamespace(holdout=holdout))
    out = merge_writes(
        item(1, cls='car', results={'class_opinions': [ROW]}, class_claim_id=None),
        MergeDecision(0, 'merge', 0, take_incoming_label=True),
        cast('Seen', held),
        job_id=uuid.uuid4(),
        source_slug='b',
        held_origin='a:c1',
        op_id=uuid.uuid4(),
        rename=lambda _name: ('car', 1),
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
